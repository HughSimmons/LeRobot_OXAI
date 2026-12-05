"""Learn a grasp offset as a function of pickup (x, y), via simulation-in-the-loop PPO.

A tiny actor-critic MLP maps a board-frame (x, y) pickup point to a grasp-offset
delta from the tuned default (actor) and a value estimate (critic). Each episode is
a single step (sample xy, take one action, get one reward, done) -- a contextual
bandit, not a multi-step MDP -- so PPO here reduces to: collect a batch of episodes
under the current policy, then run a few clipped-ratio update epochs against the
frozen advantage (reward - old value) from that batch. Place offset and destination
square are fixed; only the grasp offset is learned. Needs the pybullet+torch env
(see ../realsimenv.yml -- gold_mask_batch's cloned env also has torch and works).

The arm is always driven to the real, continuous xy -- never a snapped square
centre -- but move_steps/lift_height (how the trajectory is planned) are chosen
as if it were the square it's nearest to, since default_move_steps_for_points()
already derives those from the nearest square internally. So planning benefits
from "this is basically a d4-ish move" without the simulated pick itself ever
targeting anywhere but the piece's actual position.

--sim-method chooses how each episode's pick is simulated:
  inprocess  (default) -- calls multisim_chess_fast directly in this process, as
             run_episode() always has. Fast: reuses one physics client all run.
  subprocess -- launches build_general_xy_lookup.py as a fresh subprocess per
             episode, exactly as move_to_click.py's pick_piece() does for a real
             pick (same piece/tracking env, --grid-radius 0, the RL-sampled offset
             passed as --grasp-offset). Matches Oliver's real pipeline exactly
             (see offset_predictor_test.py), but each episode pays a full
             process-and-physics-client startup cost -- much slower, only use it
             to sanity-check the in-process path, not for real training volumes.

--workers N (default 1, sequential) parallelises a batch's episodes across N
worker processes, each with its own independent PyBullet physics client (one
process per episode's worth of simulation, not threads: PyBullet isn't safely
shared across threads in one process). Only the simulation itself is
parallelised -- sampling an action from the policy is cheap and stays serial in
the main process, so the batch's xy/delta/log_prob/value tensors used for the
PPO update are unaffected by whether workers > 1.
"""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pybullet as p
import torch
import torch.nn as nn

LOWLEVEL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LOWLEVEL))

# Matches move_to_click.py's pick_sim_env(piece_type("rook")) -- the only fully-
# measured piece -- plus EXACT_TRACKING_ENV (plan against an idealised, unsagged
# arm; see offset_predictor_test.py for the same constants). Set with setdefault,
# before importing multisim_chess_fast/board_coordinates below, since those read
# these into module-level constants at import time: setting them only for the
# subprocess path (run_episode_subprocess) would leave the in-process path
# (run_episode) on different defaults -- plain cylinder, measured nonzero sag --
# and the two --sim-method options would then differ by more than just which
# process runs the sim.
PIECE_SIM_ENV = {
    "LOOKUP_GRASP_Z_OFFSET_M": "0.040000",
    "LOOKUP_PIECE_MODEL": "rook_kiri",
    "ROOK_KIRI_COLLISION_MODEL": "banded_hulls",
}
EXACT_TRACKING_ENV = {"SIM_JOINT_OFFSETS_DEG": "0 0 0 0 0", "SIM_JOINT_FRICTION_DEG": "0 0 0 0 0"}
for _key, _value in {**PIECE_SIM_ENV, **EXACT_TRACKING_ENV}.items():
    os.environ.setdefault(_key, _value)

from board_coordinates import XYPoint
from build_general_xy_lookup import (
    DEFAULT_GRASP_OFFSET,
    DEFAULT_PLACE_OFFSET,
    default_move_steps_for_points,
    result_is_suitable,
)
from chess_traj import lift_height_for_square
import multisim_chess_fast as sim

TARGET_SQUARE = "d6"
MAX_DELTA_M = 0.01  # cap the actor's grasp-offset correction, metres
CLIP_EPS = 0.2       # PPO's clipped-ratio range, [1-CLIP_EPS, 1+CLIP_EPS]
VALUE_COEF = 0.5
ENTROPY_COEF = 0.01
ACTOR_INIT_SCALE = 1e-3  # keeps the actor's initial output near zero delta (i.e. near DEFAULT_GRASP_OFFSET)
MIN_STD_M = 0.001  # floor on action std, metres -- stops PPO's entropy collapsing exploration to ~0
# --grasp-only: stop the sim once the lift waypoint finishes, skipping
# transport/place/release entirely -- most of an episode's simulated time, since
# place offset is fixed and never learned anyway. Triggers on reaching that
# waypoint, not on pickup_success, so failed grasps (which never set
# pickup_success) get the same speedup as successful ones, not just successes.
# Settle steps after the waypoint, to let the grasp stabilise before reading it.
GRASP_ONLY_SETTLE_STEPS = 30
_episode_counter = itertools.count()

# Per-episode log: one JSON line per episode (pickup xy, grasp offset attempted,
# outcome), appended across runs so a history accumulates rather than being
# overwritten. JSONL rather than CSV to match the rest of the repo's convention
# (e.g. gold_mask_batch/output/index.jsonl) and to allow adding fields later
# without a fixed column schema.
DEFAULT_EPISODE_LOG_PATH = Path(__file__).resolve().parent / "episode_log.jsonl"
DEFAULT_CHECKPOINT_PATH = Path(__file__).resolve().parent / "policy_checkpoint.pt"


def log_episode(log_path: Path, xy: np.ndarray, grasp_offset: np.ndarray, reward: float, **extra) -> None:
    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "pickup_xy_m": [float(xy[0]), float(xy[1])],
        "grasp_offset_m": [float(v) for v in grasp_offset],
        "reward": float(reward),
        "success": bool(reward > 0),
        "board_origin": list(sim.board_origin),
        **extra,
    }
    with open(log_path, "a") as f:
        f.write(json.dumps(record) + "\n")


class ActorCritic(nn.Module):
    """(x, y) -> (mean grasp-offset delta, action log-std, state value)."""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(2, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.actor_mean = nn.Linear(hidden, 3)
        # Small init so the policy starts as "the tuned default grasp offset plus a
        # tiny random nudge" rather than an arbitrary (possibly large) offset.
        nn.init.uniform_(self.actor_mean.weight, -ACTOR_INIT_SCALE, ACTOR_INIT_SCALE)
        nn.init.uniform_(self.actor_mean.bias, -ACTOR_INIT_SCALE, ACTOR_INIT_SCALE)
        self.log_std = nn.Parameter(torch.full((3,), -5.0))  # ~0.007m initial std, learned
        self.critic = nn.Linear(hidden, 1)

    def forward(self, xy: torch.Tensor) -> tuple[torch.distributions.Normal, torch.Tensor]:
        features = self.trunk(xy)
        mean_delta = MAX_DELTA_M * torch.tanh(self.actor_mean(features))
        std = self.log_std.exp().clamp(min=MIN_STD_M)
        dist = torch.distributions.Normal(mean_delta, std)
        value = self.critic(features).squeeze(-1)
        return dist, value


def sample_pickup_xy() -> np.ndarray:
    x_min, x_max, y_min, y_max = sim.board_xy_bounds()
    margin = 0.02  # keep off the board edge
    x = np.random.uniform(x_min + margin, x_max - margin)
    y = np.random.uniform(y_min + margin, y_max - margin)
    return np.array([x, y], dtype=np.float32)


def grasp_only_is_suitable(result: dict) -> bool:
    """Success criterion for --grasp-only: was the piece lifted, full stop.

    Does NOT check final_tilt_deg: that field is measured while the piece is
    still mid-transport in the gripper (grasp_only stops right after the lift
    waypoint, long before any settling), so it reflects normal carry-tilt from
    being swung, not grasp quality -- checked once empirically at 20 deg on a
    known-good grasp, comfortably over FINAL_TILT_TARGET_DEG=15, which that
    threshold was tuned for a *settled, placed* piece, not one still being
    carried. result_is_suitable() can't be used either way here, since it also
    checks xy_error/release fields a grasp-only run never computes.
    """
    return bool(result.get("pickup_success"))


def run_episode(xy: np.ndarray, grasp_offset: np.ndarray, grasp_only: bool = False) -> float:
    """Run one pick (-and-place, unless grasp_only) in sim at the real xy with
    grasp_offset; return +-1 reward.

    The arm is driven to the actual continuous xy, not a snapped square centre --
    only the *planning parameters* are chosen as if it were the square it's
    nearest to. default_move_steps_for_points(start, target) already does this
    internally (it calls nearest_board_square() on both points to classify the
    move as long/short and pick the step count), so passing the real xy straight
    through already gives that square's move_steps/lift_height without needing to
    replace the actual simulated target.

    grasp_only=True stops the sim once the lift waypoint completes (see
    GRASP_ONLY_SETTLE_STEPS), skipping transport/place/release -- most of an
    episode's simulated time -- since place offset is fixed, never learned.
    Triggers on that waypoint, not on pickup_success, so failed grasps are sped
    up the same as successful ones.
    """
    start = XYPoint(float(xy[0]), float(xy[1]))
    target = XYPoint(*sim.location_world_xy(TARGET_SQUARE, board_origin=sim.board_origin))
    move_steps, _ = default_move_steps_for_points(start, target, board_origin=sim.board_origin)
    lift_height = lift_height_for_square(TARGET_SQUARE)
    world = sim.setup_sim_world(start)
    try:
        result = sim.run_sim_move(
            world, start, target, grasp_offset,
            place_offset=DEFAULT_PLACE_OFFSET, return_metrics=True,
            record_video=False, move_steps_per_waypoint=move_steps,
            lift_height=lift_height, placement_lower_steps=10,
            stop_after_lift_waypoint_settle_steps=GRASP_ONLY_SETTLE_STEPS if grasp_only else None,
        )
    finally:
        p.removeState(world["state_id"])
    is_suitable = grasp_only_is_suitable if grasp_only else result_is_suitable
    return 1.0 if is_suitable(result) else -1.0


def run_episode_subprocess(xy: np.ndarray, grasp_offset: np.ndarray) -> float:
    """Run one pick via build_general_xy_lookup.py as a subprocess, exactly as
    move_to_click.py's pick_piece() does (same piece/tracking env, --grid-radius 0
    so only this one offset is tried, --grasp-offset fixed to the RL-sampled
    offset). See offset_predictor_test.py, which checks this agrees with
    run_episode(). Deletes its per-episode output directory before returning.

    Like run_episode(), --from-xy is the real xy, not a snapped square centre --
    build_general_xy_lookup.py's own main() derives move_steps/lift_height from
    the nearest square internally, the same as run_episode() does.
    """
    target_xy = sim.location_world_xy(TARGET_SQUARE, board_origin=sim.board_origin)
    board_x, board_y, _ = sim.board_origin
    from_board = (float(xy[0]) - board_x, float(xy[1]) - board_y)
    to_board = (target_xy[0] - board_x, target_xy[1] - board_y)

    episode_id = next(_episode_counter)
    from_name = f"rl_ep{episode_id}"
    output_dir = LOWLEVEL / "continous_offsets" / "output" / f"subproc_{episode_id:06d}_{time.strftime('%Y%m%d-%H%M%S')}"
    cmd = [
        sys.executable, str(LOWLEVEL / "build_general_xy_lookup.py"),
        "--from-xy", f"{from_board[0]:.6f}", f"{from_board[1]:.6f}",
        "--to-xy", f"{to_board[0]:.6f}", f"{to_board[1]:.6f}",
        "--frame", "board",
        "--from-name", from_name, "--to-name", TARGET_SQUARE,
        "--output-dir", str(output_dir),
        "--grid-radius", "0",
        "--grasp-offset", f"{grasp_offset[0]:.6f}", f"{grasp_offset[1]:.6f}", f"{grasp_offset[2]:.6f}",
    ]
    env = {**os.environ, **PIECE_SIM_ENV, **EXACT_TRACKING_ENV}
    lerobot_src = str(LOWLEVEL / "lerobot" / "src")
    env["PYTHONPATH"] = os.pathsep.join(p_ for p_ in (lerobot_src, env.get("PYTHONPATH")) if p_)
    try:
        code = subprocess.run(
            cmd, cwd=str(LOWLEVEL), env=env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        ).returncode
        if code != 0:
            return -1.0
        data = json.loads((output_dir / f"{from_name}_to_{TARGET_SQUARE}.json").read_text())
        return 1.0 if data.get("success") else -1.0
    finally:
        shutil.rmtree(output_dir, ignore_errors=True)


def _run_one_episode(task: tuple[str, np.ndarray, np.ndarray, bool]) -> float:
    """Top-level (picklable) dispatch for pool workers: run exactly one
    episode's simulation. Each worker process gets its own PyBullet physics
    client the first time run_episode()/run_episode_subprocess() calls
    sim.setup_sim_world() -- nothing to initialise explicitly here.
    """
    sim_method, xy, grasp_offset, grasp_only = task
    if sim_method == "subprocess":
        return run_episode_subprocess(xy, grasp_offset)
    return run_episode(xy, grasp_offset, grasp_only=grasp_only)


def collect_batch(
    policy: ActorCritic, batch_size: int, sim_method: str = "inprocess", grasp_only: bool = False,
    log_path: Path | None = None, update_idx: int | None = None, pool: "mp.pool.Pool | None" = None,
):
    """Roll out batch_size episodes under the current policy (no grad).

    Sampling an action from the policy is serial (cheap, one forward pass per
    episode); running the simulation for all batch_size episodes is dispatched
    to pool if given (parallel across worker processes), else run serially in
    this process -- see _run_one_episode and the module docstring's --workers
    section. grasp_only is only supported for sim_method="inprocess" --
    build_general_xy_lookup.py (the subprocess path) has no equivalent flag.
    """
    xy_batch, delta_batch, old_log_prob_batch, value_batch = [], [], [], []
    for _ in range(batch_size):
        xy = sample_pickup_xy()
        with torch.no_grad():
            dist, value = policy(torch.from_numpy(xy))
            delta = dist.sample()
            log_prob = dist.log_prob(delta).sum()
        xy_batch.append(xy)
        delta_batch.append(delta)
        old_log_prob_batch.append(log_prob)
        value_batch.append(value)

    grasp_offsets = [DEFAULT_GRASP_OFFSET + delta.numpy() for delta in delta_batch]
    tasks = [(sim_method, xy_batch[i], grasp_offsets[i], grasp_only) for i in range(batch_size)]
    reward_batch = pool.map(_run_one_episode, tasks) if pool is not None else [_run_one_episode(t) for t in tasks]

    if log_path is not None:
        for xy, grasp_offset, reward in zip(xy_batch, grasp_offsets, reward_batch):
            log_episode(
                log_path, xy, grasp_offset, reward,
                update=update_idx, sim_method=sim_method, grasp_only=grasp_only,
            )

    return (
        torch.from_numpy(np.stack(xy_batch)),
        torch.stack(delta_batch),
        torch.stack(old_log_prob_batch),
        torch.tensor(reward_batch, dtype=torch.float32),
        torch.stack(value_batch),
    )


def ppo_update(policy: ActorCritic, optimizer, batch, epochs: int) -> None:
    xy, delta, old_log_prob, reward, old_value = batch
    advantage = reward - old_value
    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

    for _ in range(epochs):
        dist, value = policy(xy)
        new_log_prob = dist.log_prob(delta).sum(dim=-1)
        ratio = torch.exp(new_log_prob - old_log_prob)

        clipped_ratio = torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS)
        policy_loss = -torch.min(ratio * advantage, clipped_ratio * advantage).mean()
        value_loss = ((value - reward) ** 2).mean()
        entropy = dist.entropy().sum(dim=-1).mean()

        loss = policy_loss + VALUE_COEF * value_loss - ENTROPY_COEF * entropy
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def train(
    updates: int, batch_size: int, epochs: int, lr: float,
    sim_method: str = "inprocess", seed: int | None = None, grasp_only: bool = False,
    log_path: Path | None = DEFAULT_EPISODE_LOG_PATH, workers: int = 1,
    checkpoint_path: Path | None = DEFAULT_CHECKPOINT_PATH, checkpoint_every: int = 25,
) -> None:
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)
    sim.ensure_physics_connected()
    policy = ActorCritic()
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    if log_path is not None:
        print(f"Logging each episode to {log_path}")

    pool = mp.get_context("spawn").Pool(workers) if workers > 1 else None
    if pool is not None:
        print(f"Running episodes across {workers} worker processes")
    try:
        for update in range(1, updates + 1):
            batch = collect_batch(
                policy, batch_size, sim_method=sim_method, grasp_only=grasp_only,
                log_path=log_path, update_idx=update, pool=pool,
            )
            _, delta, _, reward, _ = batch
            ppo_update(policy, optimizer, batch, epochs)

            success_rate = (reward > 0).float().mean().item()
            print(f"update {update:4d}  batch_size={batch_size}  sim_method={sim_method}  "
                  f"success_rate={success_rate:.2f}  "
                  f"mean_delta_mm={(1000 * delta.mean(dim=0)).detach().numpy().round(2)}  "
                  f"mean_abs_delta_mm={(1000 * delta.abs().mean(dim=0)).detach().numpy().round(2)}  "
                  f"std_mm={(1000 * policy.log_std.exp().clamp(min=MIN_STD_M)).detach().numpy().round(2)}")

            if checkpoint_path is not None and checkpoint_every > 0 and update % checkpoint_every == 0:
                torch.save(policy.state_dict(), checkpoint_path)
                print(f"Saved policy checkpoint to {checkpoint_path} (update {update})")
    finally:
        if pool is not None:
            pool.close()
            pool.join()
        if checkpoint_path is not None:
            torch.save(policy.state_dict(), checkpoint_path)
            print(f"Saved policy checkpoint to {checkpoint_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--updates", type=int, default=50, help="number of rollout+update cycles")
    parser.add_argument("--batch-size", type=int, default=16, help="episodes collected per update")
    parser.add_argument("--epochs", type=int, default=4, help="PPO update epochs per batch")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--sim-method", choices=["inprocess", "subprocess"], default="inprocess",
        help="inprocess (fast, default) or subprocess (matches move_to_click.py's "
             "pick_piece exactly, much slower -- see module docstring)",
    )
    parser.add_argument("--seed", type=int, default=None, help="seed numpy/torch RNG for reproducible comparisons")
    parser.add_argument(
        "--grasp-only", action="store_true",
        help="stop the sim once the lift waypoint completes, skipping transport/place/"
             "release (most of an episode's time) for both successful and failed grasps "
             "alike. inprocess only (no subprocess support).",
    )
    parser.add_argument(
        "--log-path", type=str, default=str(DEFAULT_EPISODE_LOG_PATH),
        help="append one JSON line per episode here (pickup xy, grasp offset tried, "
             f"outcome). Default: {DEFAULT_EPISODE_LOG_PATH}. Pass an empty string to disable.",
    )
    parser.add_argument(
        "--workers", type=int, default=1,
        help="parallelise each batch's episodes across this many worker processes "
             "(default 1 = sequential, same as before). See module docstring.",
    )
    parser.add_argument(
        "--checkpoint-path", type=str, default=str(DEFAULT_CHECKPOINT_PATH),
        help="save the trained policy's state_dict here when training ends (normal "
             f"completion or Ctrl-C). Default: {DEFAULT_CHECKPOINT_PATH}. Pass an "
             "empty string to disable.",
    )
    parser.add_argument(
        "--checkpoint-every", type=int, default=25,
        help="also save the checkpoint every N updates during training, not just at "
             "the end -- a Ctrl-C with --workers > 1 doesn't always propagate cleanly "
             "to the final save, so this guarantees a recent checkpoint survives that "
             "case. Default: 25. Pass 0 to disable periodic saves (end-of-run save only).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        args.updates, args.batch_size, args.epochs, args.lr,
        sim_method=args.sim_method, seed=args.seed, grasp_only=args.grasp_only,
        log_path=Path(args.log_path) if args.log_path else None, workers=args.workers,
        checkpoint_path=Path(args.checkpoint_path) if args.checkpoint_path else None,
        checkpoint_every=args.checkpoint_every,
    )

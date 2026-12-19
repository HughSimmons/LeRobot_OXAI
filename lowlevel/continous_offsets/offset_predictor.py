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
# multisim_chess_fast's own SIM_BOARD_ORIGIN_X default (0.2926) is stale for this
# training lineage -- every checkpoint here was trained at board_origin_x=0.27,
# and silently falling back to 0.2926 (e.g. a launch command that forgot to
# export the env var) puts episodes on a different physical board position
# without anyone noticing until a results comparison looks off. Pin 0.27 as
# THIS script's default so that no longer happens unnoticed; still overridable
# by exporting SIM_BOARD_ORIGIN_X before launch if a run genuinely needs to.
BOARD_ORIGIN_ENV = {"SIM_BOARD_ORIGIN_X": "0.27"}
for _key, _value in {**PIECE_SIM_ENV, **EXACT_TRACKING_ENV, **BOARD_ORIGIN_ENV}.items():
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
from dls_planner_adapter import build_dls_trajectory_override

TARGET_SQUARE = "d6"
MAX_DELTA_M = 0.0225  # cap the actor's grasp-offset correction, metres (was 0.01 through
# the 540-update checkpoint, then 0.015 through the 15mm-cap overnight checkpoint -- see
# --rescale-checkpoint-cap for resuming from a checkpoint trained under a different cap
# without an initial behaviour jump)
CLIP_EPS = 0.2       # PPO's clipped-ratio range, [1-CLIP_EPS, 1+CLIP_EPS]
VALUE_COEF = 0.5
ENTROPY_COEF = 0.01
ACTOR_INIT_SCALE = 1e-3  # keeps the actor's initial output near zero delta (i.e. near DEFAULT_GRASP_OFFSET)
MIN_STD_M = 0.001  # floor on action std, metres -- stops PPO's entropy collapsing exploration to ~0
# policy_input_xy() used to shift xy's x-component when board_origin moved, to
# preserve "same position relative to the board -> same network input". Tried
# and removed: the DLS planner's reach-dependent nullspace behaviour (wrist-roll
# rotating smoothly with distance from the robot, see dls_planner_adapter's
# baseline_fixed_jaw_tip_xyz survey) is anchored to the robot's fixed base in
# WORLD coordinates, not to the board -- the board moving doesn't change what
# the planner does at a given world position. So "same board-relative position"
# is the wrong invariant to preserve across a board move; "same world position"
# is. Confirmed by a direct case: after shifting the board 2.26cm, file f's new
# world-x landed almost exactly on old file e's boundary, yet the (then-shifted)
# network input mapped it to old file f's input number instead -- it was being
# told to act like the far file it now merely *labelled* 'f', not the actually-
# easier geometry its real world position has always had. policy_input_xy is now
# a no-op: xy is fed to the policy exactly as sampled, in world coordinates.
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


class ActorCriticSeparateTrunks(nn.Module):
    """Same (x, y) -> (mean grasp-offset delta, action log-std, state value)
    interface as ActorCritic, but the actor and critic each get their own
    2-layer MLP instead of sharing one trunk -- so a gradient driven by the
    critic's value loss on one board region can no longer move features the
    actor also reads for a different region, and vice versa. Same forward
    signature as ActorCritic, so it drops straight into train()/collect_batch/
    ppo_update unchanged; only the module construction differs.
    """

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.actor_trunk = nn.Sequential(nn.Linear(2, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.actor_mean = nn.Linear(hidden, 3)
        nn.init.uniform_(self.actor_mean.weight, -ACTOR_INIT_SCALE, ACTOR_INIT_SCALE)
        nn.init.uniform_(self.actor_mean.bias, -ACTOR_INIT_SCALE, ACTOR_INIT_SCALE)
        self.log_std = nn.Parameter(torch.full((3,), -5.0))
        self.critic_trunk = nn.Sequential(nn.Linear(2, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.critic = nn.Linear(hidden, 1)

    def forward(self, xy: torch.Tensor) -> tuple[torch.distributions.Normal, torch.Tensor]:
        actor_features = self.actor_trunk(xy)
        mean_delta = MAX_DELTA_M * torch.tanh(self.actor_mean(actor_features))
        std = self.log_std.exp().clamp(min=MIN_STD_M)
        dist = torch.distributions.Normal(mean_delta, std)
        value = self.critic(self.critic_trunk(xy)).squeeze(-1)
        return dist, value


class ActorCriticTipFeature(nn.Module):
    """Copy of ActorCritic with 3 extra inputs: the DLS planner's baseline
    (grasp_offset=0) fixed-jaw-tip xyz for this pickup point (see
    dls_planner_adapter.baseline_fixed_jaw_tip_xyz) appended after xy, in the
    same raw-metres convention xy itself uses (no additional normalisation).
    Exists only for backtesting whether giving the network direct access to
    this planner-geometry signal (found to rotate smoothly and non-trivially
    with board position even at zero offset) helps it learn the correction
    faster/more accurately than inferring it purely from reward. A fully
    separate class (not a modified ActorCritic) so existing checkpoints and
    the default training path are completely unaffected.
    """

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(5, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.actor_mean = nn.Linear(hidden, 3)
        nn.init.uniform_(self.actor_mean.weight, -ACTOR_INIT_SCALE, ACTOR_INIT_SCALE)
        nn.init.uniform_(self.actor_mean.bias, -ACTOR_INIT_SCALE, ACTOR_INIT_SCALE)
        self.log_std = nn.Parameter(torch.full((3,), -5.0))
        self.critic = nn.Linear(hidden, 1)

    def forward(self, features_in: torch.Tensor) -> tuple[torch.distributions.Normal, torch.Tensor]:
        features = self.trunk(features_in)
        mean_delta = MAX_DELTA_M * torch.tanh(self.actor_mean(features))
        std = self.log_std.exp().clamp(min=MIN_STD_M)
        dist = torch.distributions.Normal(mean_delta, std)
        value = self.critic(features).squeeze(-1)
        return dist, value


def policy_input_xy(xy: torch.Tensor) -> torch.Tensor:
    """Identity -- see the comment above TARGET_SQUARE's ActorCritic-input
    constants block for why a board-relative input shift was tried and
    removed. Kept as a passthrough (rather than deleted) so call sites read as
    "this is deliberately the policy's raw input point", not an oversight.
    """
    return xy


def tip_feature_xyz(xy: np.ndarray) -> np.ndarray:
    """baseline_fixed_jaw_tip_xyz for this pickup xy, in raw world coordinates
    -- see policy_input_xy's comment; no board-relative shift is applied here
    either, for the same reason.
    """
    from dls_planner_adapter import baseline_fixed_jaw_tip_xyz
    start = XYPoint(float(xy[0]), float(xy[1]))
    tip = baseline_fixed_jaw_tip_xyz(start, TARGET_SQUARE)
    return tip.astype(np.float32)


FILES = "abcdefgh"


def sample_pickup_xy(restrict_file: str | None = None) -> np.ndarray:
    """Sample a continuous pickup xy, uniformly across the whole board by
    default. restrict_file (e.g. "h") instead samples x only within that
    file's column (margin-adjusted), while y still ranges over the full
    board -- i.e. "any rank of file h" rather than any square on the board.
    """
    x_min, x_max, y_min, y_max = sim.board_xy_bounds()
    margin = 0.02  # keep off the board edge
    if restrict_file is not None:
        file_idx = FILES.index(restrict_file)
        square_size = (x_max - x_min) / 8.0
        x_min = x_min + file_idx * square_size
        x_max = x_min + square_size
        margin = square_size * 0.1  # a file is much narrower than the whole board
    x = np.random.uniform(x_min + margin, x_max - margin)
    y = np.random.uniform(y_min + margin, y_max - margin)
    return np.array([x, y], dtype=np.float32)


def network_for_xy(xy: np.ndarray) -> str:
    """Which half-board network (see train_two_networks) a pickup xy belongs
    to: "ad" for files a-d, "eh" for e-h. The board's 8 files are equal width,
    so the a-d/e-h boundary is exactly the board's x midpoint -- this doesn't
    need to know about individual file boundaries.
    """
    x_min, x_max, _, _ = sim.board_xy_bounds()
    return "ad" if xy[0] < (x_min + x_max) / 2 else "eh"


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


def run_episode(
    xy: np.ndarray, grasp_offset: np.ndarray, grasp_only: bool = False, planner: str = "chess_traj",
    lift_threshold_mode: str = "relative_to_start", gripper_dist_penalty_coef: float = 0.0,
    pre_close_disturbance_penalty: float = 0.0,
) -> tuple[float, bool]:
    """Run one pick (-and-place, unless grasp_only) in sim at the real xy with
    grasp_offset; return (+-1 reward, piece_disturbed_before_close).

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

    planner="dls" replaces chess_traj's trajectory generation with
    dls_planner_adapter's DLSNullspacePlanner, via run_sim_move's
    trajectory_override seam -- everything downstream (PyBullet stepping,
    success scoring) is unchanged. build_dls_trajectory_override() returns the
    DLS planner's sparse key-waypoint array (not its dense 240 Hz commands), so
    the usual move_steps smoothing (run_sim_move's own interpolate_joints())
    still applies, same as for chess_traj's output.

    lift_threshold_mode (only affects grasp_only's pickup_success, see
    run_sim_move): "absolute" (default) checks against a fixed world-frame z;
    "relative_to_start" instead requires the piece to rise a fixed amount above
    its own resting z for this episode, which found far-file (esp. h) training
    was discounting a lot of near-misses as outright failures under the fixed
    threshold.

    gripper_dist_penalty_coef (default 0.0 = no shaping): when > 0, subtracts
    coef * piece_to_fixed_jaw_dist_at_close (metres, see run_sim_move/
    multisim_chess_fast.fixed_jaw_tip_world_pos) from the +-1 reward -- a dense
    shaping signal for how far the piece sat from the fixed jaw's tip at the
    instant the gripper was about to close, on top of the sparse success/fail
    outcome. Reward is otherwise unchanged (this only ever makes it worse, never
    better, since the distance is non-negative) when this stays at its default.

    pre_close_disturbance_penalty (default 0.0 = no shaping): when nonzero,
    subtracts this flat amount from the +-1 reward if the piece moved more
    than PIECE_DISTURBANCE_THRESHOLD_M (see multisim_chess_fast) from its
    resting position at any point before the robot arrives at the close
    waypoint (see piece_disturbed_before_close) -- i.e. the gripper clipped or
    collided with the piece on approach, before it was even level with the
    pick position. Flat, not scaled by how much it moved, since the triggering
    event (a collision during approach) is itself binary.
    """
    start = XYPoint(float(xy[0]), float(xy[1]))
    target = XYPoint(*sim.location_world_xy(TARGET_SQUARE, board_origin=sim.board_origin))
    move_steps, _ = default_move_steps_for_points(start, target, board_origin=sim.board_origin)
    lift_height = lift_height_for_square(TARGET_SQUARE)
    world = sim.setup_sim_world(start)
    try:
        if planner == "dls":
            trajectory_override = build_dls_trajectory_override(
                start, TARGET_SQUARE, grasp_offset, place_offset=DEFAULT_PLACE_OFFSET,
            )
            result = sim.run_sim_move(
                world, start, target, grasp_offset,
                place_offset=DEFAULT_PLACE_OFFSET, return_metrics=True,
                record_video=False, move_steps_per_waypoint=move_steps,
                lift_height=lift_height, placement_lower_steps=10,
                stop_after_lift_waypoint_settle_steps=GRASP_ONLY_SETTLE_STEPS if grasp_only else None,
                trajectory_override=trajectory_override,
                lift_threshold_mode=lift_threshold_mode,
            )
        else:
            result = sim.run_sim_move(
                world, start, target, grasp_offset,
                place_offset=DEFAULT_PLACE_OFFSET, return_metrics=True,
                record_video=False, move_steps_per_waypoint=move_steps,
                lift_height=lift_height, placement_lower_steps=10,
                stop_after_lift_waypoint_settle_steps=GRASP_ONLY_SETTLE_STEPS if grasp_only else None,
                lift_threshold_mode=lift_threshold_mode,
            )
    finally:
        p.removeState(world["state_id"])
    is_suitable = grasp_only_is_suitable if grasp_only else result_is_suitable
    reward = 1.0 if is_suitable(result) else -1.0
    if gripper_dist_penalty_coef:
        dist = result.get("piece_to_fixed_jaw_dist_at_close")
        if dist is not None:
            reward -= gripper_dist_penalty_coef * dist
    disturbed = bool(result.get("piece_disturbed_before_close"))
    if pre_close_disturbance_penalty and disturbed:
        reward -= pre_close_disturbance_penalty
    # disturbed is returned separately (not folded into reward alone) so it can
    # be logged and analysed even when pre_close_disturbance_penalty is 0 --
    # otherwise a disturbed-but-unpenalised episode is indistinguishable from
    # a clean one once only the reward is looked at.
    return reward, disturbed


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


def _run_one_episode(task: tuple[str, np.ndarray, np.ndarray, bool, str, str, float, float]) -> tuple[float, bool]:
    """Top-level (picklable) dispatch for pool workers: run exactly one
    episode's simulation. Each worker process gets its own PyBullet physics
    client the first time run_episode()/run_episode_subprocess() calls
    sim.setup_sim_world() -- nothing to initialise explicitly here. Returns
    (reward, piece_disturbed_before_close) -- the subprocess path doesn't
    track disturbance, so it always reports False there.
    """
    (
        sim_method, xy, grasp_offset, grasp_only, planner, lift_threshold_mode,
        gripper_dist_penalty_coef, pre_close_disturbance_penalty,
    ) = task
    if sim_method == "subprocess":
        return run_episode_subprocess(xy, grasp_offset), False
    return run_episode(
        xy, grasp_offset, grasp_only=grasp_only, planner=planner,
        lift_threshold_mode=lift_threshold_mode,
        gripper_dist_penalty_coef=gripper_dist_penalty_coef,
        pre_close_disturbance_penalty=pre_close_disturbance_penalty,
    )


def collect_batch(
    policy: ActorCritic, batch_size: int, sim_method: str = "inprocess", grasp_only: bool = False,
    log_path: Path | None = None, update_idx: int | None = None, pool: "mp.pool.Pool | None" = None,
    planner: str = "chess_traj", restrict_file: str | None = None, stratify_files: bool = False,
    file_subset: str | None = None,
    lift_threshold_mode: str = "relative_to_start", gripper_dist_penalty_coef: float = 0.0,
    pre_close_disturbance_penalty: float = 0.0,
):
    """Roll out batch_size episodes under the current policy (no grad).

    Sampling an action from the policy is serial (cheap, one forward pass per
    episode); running the simulation for all batch_size episodes is dispatched
    to pool if given (parallel across worker processes), else run serially in
    this process -- see _run_one_episode and the module docstring's --workers
    section. grasp_only is only supported for sim_method="inprocess" --
    build_general_xy_lookup.py (the subprocess path) has no equivalent flag.
    planner is likewise inprocess-only (see parse_args()'s --planner check).
    restrict_file, if set, samples every episode's xy from only that file
    (see sample_pickup_xy()) instead of the whole board.
    stratify_files cycles each episode's file through file_subset (default:
    all of FILES) round-robin (sample_pickup_xy(restrict_file=...) per
    episode) instead of either of the above, giving every file in the subset
    an equal (floor(batch_size/len(subset)), ceil(...)) share -- unlike
    whole-board uniform sampling, where the single global edge margin trims
    part of file "a"'s (and "h"'s) width, systematically under-sampling them
    relative to b-g even before any run-to-run noise. Mutually exclusive with
    restrict_file. file_subset (e.g. "abcd" for a two-network a-d/e-h split)
    is only meaningful together with stratify_files=True.
    """
    assert not (stratify_files and restrict_file is not None), \
        "stratify_files and restrict_file are mutually exclusive"
    stratify_pool = list(file_subset) if file_subset is not None else list(FILES)
    xy_batch, delta_batch, old_log_prob_batch, value_batch, file_batch = [], [], [], [], []
    for i in range(batch_size):
        episode_file = stratify_pool[i % len(stratify_pool)] if stratify_files else restrict_file
        xy = sample_pickup_xy(restrict_file=episode_file)
        with torch.no_grad():
            dist, value = policy(policy_input_xy(torch.from_numpy(xy)))
            delta = dist.sample()
            log_prob = dist.log_prob(delta).sum()
        xy_batch.append(xy)
        delta_batch.append(delta)
        old_log_prob_batch.append(log_prob)
        value_batch.append(value)
        file_batch.append(episode_file)

    grasp_offsets = [DEFAULT_GRASP_OFFSET + delta.numpy() for delta in delta_batch]
    tasks = [
        (
            sim_method, xy_batch[i], grasp_offsets[i], grasp_only, planner, lift_threshold_mode,
            gripper_dist_penalty_coef, pre_close_disturbance_penalty,
        )
        for i in range(batch_size)
    ]
    results = pool.map(_run_one_episode, tasks) if pool is not None else [_run_one_episode(t) for t in tasks]
    reward_batch = [r for r, _ in results]
    disturbed_batch = [d for _, d in results]

    if log_path is not None:
        for xy, grasp_offset, reward, episode_file, disturbed in zip(
            xy_batch, grasp_offsets, reward_batch, file_batch, disturbed_batch,
        ):
            log_episode(
                log_path, xy, grasp_offset, reward,
                update=update_idx, sim_method=sim_method, grasp_only=grasp_only, planner=planner,
                restrict_file=episode_file, stratify_files=stratify_files,
                lift_threshold_mode=lift_threshold_mode,
                gripper_dist_penalty_coef=gripper_dist_penalty_coef,
                pre_close_disturbance_penalty=pre_close_disturbance_penalty,
                piece_disturbed_before_close=disturbed,
            )

    return (
        torch.from_numpy(np.stack(xy_batch)),
        torch.stack(delta_batch),
        torch.stack(old_log_prob_batch),
        torch.tensor(reward_batch, dtype=torch.float32),
        torch.stack(value_batch),
    )


def collect_batch_two_networks(
    policy_ad: ActorCritic, policy_eh: ActorCritic, batch_size: int, sim_method: str = "inprocess",
    grasp_only: bool = False, log_path: Path | None = None, update_idx: int | None = None,
    pool: "mp.pool.Pool | None" = None, planner: str = "chess_traj", stratify_files: bool = False,
    lift_threshold_mode: str = "relative_to_start", gripper_dist_penalty_coef: float = 0.0,
    pre_close_disturbance_penalty_ad: float = 0.0, pre_close_disturbance_penalty_eh: float = 0.0,
):
    """Like collect_batch, but for train_two_networks: every episode's xy is
    sampled from the WHOLE board (optionally stratified across all of FILES,
    same as collect_batch's stratify_files=True with no file_subset), then
    network_for_xy(xy) decides which of the two policies samples that
    episode's action and will later be updated from it -- the split into two
    networks happens automatically from each episode's own position, not from
    a --restrict-file/--file-subset choice. Returns {"ad": batch, "eh": batch}
    (collect_batch's own 5-tuple shape), with a network's entry set to None if
    no episode in this batch happened to land on its half (practically
    impossible once batch_size is large enough to matter).

    pre_close_disturbance_penalty_ad/eh apply independently per network (e.g.
    to A/B-test whether the penalty itself, rather than anything about "ad"'s
    region, is responsible for a difference in outcomes between the two).
    """
    stratify_pool = list(FILES)
    xy_batch, delta_batch, old_log_prob_batch, value_batch, file_batch, network_batch = (
        [], [], [], [], [], [],
    )
    for i in range(batch_size):
        episode_file = stratify_pool[i % len(stratify_pool)] if stratify_files else None
        xy = sample_pickup_xy(restrict_file=episode_file)
        network = network_for_xy(xy)
        policy = policy_ad if network == "ad" else policy_eh
        with torch.no_grad():
            dist, value = policy(policy_input_xy(torch.from_numpy(xy)))
            delta = dist.sample()
            log_prob = dist.log_prob(delta).sum()
        xy_batch.append(xy)
        delta_batch.append(delta)
        old_log_prob_batch.append(log_prob)
        value_batch.append(value)
        file_batch.append(episode_file)
        network_batch.append(network)

    grasp_offsets = [DEFAULT_GRASP_OFFSET + delta.numpy() for delta in delta_batch]
    penalty_for_network = {"ad": pre_close_disturbance_penalty_ad, "eh": pre_close_disturbance_penalty_eh}
    tasks = [
        (
            sim_method, xy_batch[i], grasp_offsets[i], grasp_only, planner, lift_threshold_mode,
            gripper_dist_penalty_coef, penalty_for_network[network_batch[i]],
        )
        for i in range(batch_size)
    ]
    results = pool.map(_run_one_episode, tasks) if pool is not None else [_run_one_episode(t) for t in tasks]
    reward_batch = [r for r, _ in results]
    disturbed_batch = [d for _, d in results]

    if log_path is not None:
        for xy, grasp_offset, reward, episode_file, network, disturbed in zip(
            xy_batch, grasp_offsets, reward_batch, file_batch, network_batch, disturbed_batch,
        ):
            log_episode(
                log_path, xy, grasp_offset, reward,
                update=update_idx, sim_method=sim_method, grasp_only=grasp_only, planner=planner,
                restrict_file=episode_file, stratify_files=stratify_files, network=network,
                lift_threshold_mode=lift_threshold_mode,
                gripper_dist_penalty_coef=gripper_dist_penalty_coef,
                pre_close_disturbance_penalty=penalty_for_network[network],
                piece_disturbed_before_close=disturbed,
            )

    batches = {}
    for network in ("ad", "eh"):
        idxs = [i for i in range(batch_size) if network_batch[i] == network]
        if not idxs:
            batches[network] = None
            continue
        batches[network] = (
            torch.from_numpy(np.stack([xy_batch[i] for i in idxs])),
            torch.stack([delta_batch[i] for i in idxs]),
            torch.stack([old_log_prob_batch[i] for i in idxs]),
            torch.tensor([reward_batch[i] for i in idxs], dtype=torch.float32),
            torch.stack([value_batch[i] for i in idxs]),
        )
    return batches


def ppo_update(policy: ActorCritic, optimizer, batch, epochs: int) -> None:
    xy, delta, old_log_prob, reward, old_value = batch
    advantage = reward - old_value
    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

    xy_for_policy = policy_input_xy(xy)
    for _ in range(epochs):
        dist, value = policy(xy_for_policy)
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


def collect_batch_tip(
    policy: ActorCriticTipFeature, batch_size: int, grasp_only: bool = False,
    log_path: Path | None = None, update_idx: int | None = None, pool: "mp.pool.Pool | None" = None,
    restrict_file: str | None = None, lift_threshold_mode: str = "relative_to_start",
    gripper_dist_penalty_coef: float = 0.0,
):
    """Like collect_batch, but for ActorCriticTipFeature: the policy also sees
    tip_feature_xyz(xy) alongside xy. inprocess + dls planner only -- the tip
    feature is specific to the DLS planner this was built to investigate.
    """
    xy_batch, delta_batch, old_log_prob_batch, value_batch = [], [], [], []
    for _ in range(batch_size):
        xy = sample_pickup_xy(restrict_file=restrict_file)
        tip = tip_feature_xyz(xy)
        features_in = np.concatenate([policy_input_xy(torch.from_numpy(xy)).numpy(), tip]).astype(np.float32)
        with torch.no_grad():
            dist, value = policy(torch.from_numpy(features_in))
            delta = dist.sample()
            log_prob = dist.log_prob(delta).sum()
        xy_batch.append(xy)
        delta_batch.append(delta)
        old_log_prob_batch.append(log_prob)
        value_batch.append(value)

    grasp_offsets = [DEFAULT_GRASP_OFFSET + delta.numpy() for delta in delta_batch]
    tasks = [
        ("inprocess", xy_batch[i], grasp_offsets[i], grasp_only, "dls", lift_threshold_mode, gripper_dist_penalty_coef)
        for i in range(batch_size)
    ]
    results = pool.map(_run_one_episode, tasks) if pool is not None else [_run_one_episode(t) for t in tasks]
    reward_batch = [r for r, _ in results]

    if log_path is not None:
        for xy, grasp_offset, reward in zip(xy_batch, grasp_offsets, reward_batch):
            log_episode(
                log_path, xy, grasp_offset, reward,
                update=update_idx, sim_method="inprocess", grasp_only=grasp_only, planner="dls",
                restrict_file=restrict_file, lift_threshold_mode=lift_threshold_mode,
                gripper_dist_penalty_coef=gripper_dist_penalty_coef, arch="tip_feature",
            )

    return (
        torch.from_numpy(np.stack(xy_batch)),
        torch.stack(delta_batch),
        torch.stack(old_log_prob_batch),
        torch.tensor(reward_batch, dtype=torch.float32),
        torch.stack(value_batch),
    )


def ppo_update_tip(policy: ActorCriticTipFeature, optimizer, batch, epochs: int) -> None:
    """Like ppo_update, but rebuilds each sample's 5-d [xy, tip_xyz] input --
    tip_feature_xyz is a deterministic function of xy, so this reproduces
    collect_batch_tip's input exactly without needing to store it separately.
    """
    xy, delta, old_log_prob, reward, old_value = batch
    advantage = reward - old_value
    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

    xy_np = xy.numpy()
    tips = np.stack([tip_feature_xyz(xy_np[i]) for i in range(xy_np.shape[0])])
    features_in = torch.from_numpy(
        np.concatenate([policy_input_xy(xy).numpy(), tips], axis=-1).astype(np.float32)
    )

    for _ in range(epochs):
        dist, value = policy(features_in)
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
    planner: str = "chess_traj", init_checkpoint: Path | None = None,
    restrict_file: str | None = None, rescale_checkpoint_cap: float | None = None,
    lift_threshold_mode: str = "relative_to_start", gripper_dist_penalty_coef: float = 0.0,
    weight_decay: float = 0.0, separate_trunks: bool = False, stratify_files: bool = False,
    pre_close_disturbance_penalty: float = 0.0, file_subset: str | None = None,
) -> None:
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)
    sim.ensure_physics_connected()
    print(f"Training with board_origin={tuple(sim.board_origin)}")
    policy = ActorCriticSeparateTrunks() if separate_trunks else ActorCritic()
    if init_checkpoint is not None:
        state_dict = torch.load(init_checkpoint, weights_only=True)
        if rescale_checkpoint_cap is not None:
            # The checkpoint's actor_mean was trained under a different MAX_DELTA_M
            # cap. tanh(k*z) ~= k*tanh(z) away from saturation, so pre-scaling the
            # linear layer by k = old_cap/new_cap keeps mean_delta = MAX_DELTA_M *
            # tanh(...) close to the checkpoint's original output on load (exact at
            # z=0, a good approximation elsewhere, and -- unlike leaving the weights
            # unscaled -- it explicitly pulls previously-saturated outputs (e.g. near
            # the old cap at far squares) back off the tanh plateau, giving training a
            # live gradient there again instead of a flat one).
            scale = rescale_checkpoint_cap / MAX_DELTA_M
            state_dict["actor_mean.weight"] = state_dict["actor_mean.weight"] * scale
            state_dict["actor_mean.bias"] = state_dict["actor_mean.bias"] * scale
            print(f"Rescaled actor_mean by {scale:.4f} ({rescale_checkpoint_cap}m cap -> {MAX_DELTA_M}m cap) before loading")
        policy.load_state_dict(state_dict)
        print(f"Resumed policy weights from {init_checkpoint}")
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr, weight_decay=weight_decay)
    if log_path is not None:
        print(f"Logging each episode to {log_path}")

    pool = mp.get_context("spawn").Pool(workers) if workers > 1 else None
    if pool is not None:
        print(f"Running episodes across {workers} worker processes")
    try:
        for update in range(1, updates + 1):
            batch = collect_batch(
                policy, batch_size, sim_method=sim_method, grasp_only=grasp_only,
                log_path=log_path, update_idx=update, pool=pool, planner=planner,
                restrict_file=restrict_file, stratify_files=stratify_files, file_subset=file_subset,
                lift_threshold_mode=lift_threshold_mode,
                gripper_dist_penalty_coef=gripper_dist_penalty_coef,
                pre_close_disturbance_penalty=pre_close_disturbance_penalty,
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


def train_two_networks(
    updates: int, batch_size: int, epochs: int, lr: float,
    sim_method: str = "inprocess", seed: int | None = None, grasp_only: bool = False,
    log_path: Path | None = DEFAULT_EPISODE_LOG_PATH, workers: int = 1,
    checkpoint_path_ad: Path | None = None, checkpoint_path_eh: Path | None = None,
    checkpoint_every: int = 25, planner: str = "chess_traj",
    init_checkpoint_ad: Path | None = None, init_checkpoint_eh: Path | None = None,
    stratify_files: bool = False, lift_threshold_mode: str = "relative_to_start",
    gripper_dist_penalty_coef: float = 0.0, weight_decay: float = 0.0,
    pre_close_disturbance_penalty_ad: float = 0.0, pre_close_disturbance_penalty_eh: float = 0.0,
) -> None:
    """One training loop, two independent ActorCritic policies ("ad" for
    files a-d, "eh" for e-h), each with its own weights and optimizer --
    not a shared trunk with any routing inside the network, but two whole
    separate networks with routing happening outside both of them, in
    collect_batch_two_networks: every sampled xy goes to whichever network
    owns that half of the board (network_for_xy), and each network's
    ppo_update only ever sees its own half's episodes. This directly tests
    whether cross-region gradient interference through one shared trunk (the
    earlier a/h tradeoff seen with a single network) goes away once the two
    halves can no longer touch each other's weights at all.
    """
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)
    sim.ensure_physics_connected()
    print(f"Training with board_origin={tuple(sim.board_origin)}")
    policy_ad = ActorCritic()
    policy_eh = ActorCritic()
    if init_checkpoint_ad is not None:
        policy_ad.load_state_dict(torch.load(init_checkpoint_ad, weights_only=True))
        print(f"Resumed 'ad' policy weights from {init_checkpoint_ad}")
    if init_checkpoint_eh is not None:
        policy_eh.load_state_dict(torch.load(init_checkpoint_eh, weights_only=True))
        print(f"Resumed 'eh' policy weights from {init_checkpoint_eh}")
    optimizer_ad = torch.optim.Adam(policy_ad.parameters(), lr=lr, weight_decay=weight_decay)
    optimizer_eh = torch.optim.Adam(policy_eh.parameters(), lr=lr, weight_decay=weight_decay)
    if log_path is not None:
        print(f"Logging each episode to {log_path}")

    pool = mp.get_context("spawn").Pool(workers) if workers > 1 else None
    if pool is not None:
        print(f"Running episodes across {workers} worker processes")
    try:
        for update in range(1, updates + 1):
            batches = collect_batch_two_networks(
                policy_ad, policy_eh, batch_size, sim_method=sim_method, grasp_only=grasp_only,
                log_path=log_path, update_idx=update, pool=pool, planner=planner,
                stratify_files=stratify_files, lift_threshold_mode=lift_threshold_mode,
                gripper_dist_penalty_coef=gripper_dist_penalty_coef,
                pre_close_disturbance_penalty_ad=pre_close_disturbance_penalty_ad,
                pre_close_disturbance_penalty_eh=pre_close_disturbance_penalty_eh,
            )
            stats = {}
            for network, policy, optimizer in (("ad", policy_ad, optimizer_ad), ("eh", policy_eh, optimizer_eh)):
                batch = batches[network]
                if batch is None:
                    stats[network] = None
                    continue
                _, delta, _, reward, _ = batch
                ppo_update(policy, optimizer, batch, epochs)
                stats[network] = (reward > 0).float().mean().item()

            parts = [f"update {update:4d}  batch_size={batch_size}  sim_method={sim_method}"]
            for network in ("ad", "eh"):
                parts.append(
                    f"{network}_success_rate={stats[network]:.2f}" if stats[network] is not None
                    else f"{network}_success_rate=n/a"
                )
            print("  ".join(parts))

            if checkpoint_every > 0 and update % checkpoint_every == 0:
                if checkpoint_path_ad is not None:
                    torch.save(policy_ad.state_dict(), checkpoint_path_ad)
                if checkpoint_path_eh is not None:
                    torch.save(policy_eh.state_dict(), checkpoint_path_eh)
                print(f"Saved policy checkpoints to {checkpoint_path_ad}, {checkpoint_path_eh} (update {update})")
    finally:
        if pool is not None:
            pool.close()
            pool.join()
        if checkpoint_path_ad is not None:
            torch.save(policy_ad.state_dict(), checkpoint_path_ad)
            print(f"Saved 'ad' policy checkpoint to {checkpoint_path_ad}")
        if checkpoint_path_eh is not None:
            torch.save(policy_eh.state_dict(), checkpoint_path_eh)
            print(f"Saved 'eh' policy checkpoint to {checkpoint_path_eh}")


def train_tip(
    updates: int, batch_size: int, epochs: int, lr: float,
    seed: int | None = None, grasp_only: bool = False,
    log_path: Path | None = DEFAULT_EPISODE_LOG_PATH, workers: int = 1,
    checkpoint_path: Path | None = DEFAULT_CHECKPOINT_PATH, checkpoint_every: int = 25,
    init_checkpoint: Path | None = None, restrict_file: str | None = None,
    lift_threshold_mode: str = "relative_to_start", gripper_dist_penalty_coef: float = 0.0,
    weight_decay: float = 0.0,
) -> None:
    """Like train(), but for ActorCriticTipFeature -- a separate checkpoint
    lineage from the baseline ActorCritic (different input width, no weight
    sharing possible); dls planner + inprocess only, see collect_batch_tip.
    """
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)
    sim.ensure_physics_connected()
    print(f"Training with board_origin={tuple(sim.board_origin)}")
    policy = ActorCriticTipFeature()
    if init_checkpoint is not None:
        policy.load_state_dict(torch.load(init_checkpoint, weights_only=True))
        print(f"Resumed policy weights from {init_checkpoint}")
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr, weight_decay=weight_decay)
    if log_path is not None:
        print(f"Logging each episode to {log_path}")

    pool = mp.get_context("spawn").Pool(workers) if workers > 1 else None
    if pool is not None:
        print(f"Running episodes across {workers} worker processes")
    try:
        for update in range(1, updates + 1):
            batch = collect_batch_tip(
                policy, batch_size, grasp_only=grasp_only,
                log_path=log_path, update_idx=update, pool=pool,
                restrict_file=restrict_file, lift_threshold_mode=lift_threshold_mode,
                gripper_dist_penalty_coef=gripper_dist_penalty_coef,
            )
            _, delta, _, reward, _ = batch
            ppo_update_tip(policy, optimizer, batch, epochs)

            success_rate = (reward > 0).float().mean().item()
            print(f"update {update:4d}  batch_size={batch_size}  arch=tip_feature  "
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
    parser.add_argument(
        "--init-checkpoint", type=str, default=None,
        help="load this policy_checkpoint*.pt's weights before training starts, to "
             "continue training an existing run rather than starting from scratch. "
             "Optimizer/PPO state is not saved/restored -- only the policy weights "
             "(Adam restarts fresh each time). Default: start from scratch.",
    )
    parser.add_argument(
        "--planner", choices=["chess_traj", "dls"], default="chess_traj",
        help="chess_traj (default) uses the existing per-waypoint IK chain in "
             "chess_traj.pickupmove_traj_with_metrics(). dls uses planner_dls's "
             "DLSNullspacePlanner (coupled pick/place attitude-matched IK, no fixed "
             "far-square fallback pose) via dls_planner_adapter, with collision "
             "awareness disabled for this first pass. inprocess only -- see "
             "--sim-method.",
    )
    parser.add_argument(
        "--rescale-checkpoint-cap", type=float, default=None,
        help="the MAX_DELTA_M (metres) that --init-checkpoint's policy was trained "
             "under, if different from this run's (current default: "
             f"{MAX_DELTA_M}m). When given, actor_mean's weight/bias are pre-scaled "
             "by old_cap/new_cap before loading, so the resumed policy's initial "
             "output closely matches the checkpoint's original behaviour instead of "
             "jumping by the cap ratio. Default: load unscaled (exact match only if "
             "the cap hasn't changed).",
    )
    parser.add_argument(
        "--restrict-file", type=str, default=None, choices=list(FILES),
        help="sample every episode's pickup xy from only this board file (any "
             "rank, same margin logic as the whole-board case) instead of the "
             "whole board. Default: sample from the whole board as usual.",
    )
    parser.add_argument(
        "--stratify-files", action="store_true",
        help="cycle each batch's episodes round-robin through all 8 files "
             "instead of sampling the whole board uniformly, so every file "
             "(including the edge files 'a' and 'h') gets an equal share per "
             "batch. Whole-board uniform sampling under-represents 'a' and "
             "'h' specifically, since the single global edge margin trims part "
             "of their width but none of b-g's. Mutually exclusive with "
             "--restrict-file.",
    )
    parser.add_argument(
        "--pre-close-disturbance-penalty", type=float, default=0.0,
        help="flat amount subtracted from the +-1 reward if the piece moved "
             "more than PIECE_DISTURBANCE_THRESHOLD_M (1mm, see "
             "multisim_chess_fast.py) from its resting position at any point "
             "before the robot reaches the close waypoint -- i.e. the gripper "
             "clipped/collided with the piece on approach, before it was even "
             "level with the pick position. Default 0.0 (no shaping). Ignored "
             "with --two-networks -- use --pre-close-disturbance-penalty-ad/-eh "
             "instead, to set each network's penalty independently.",
    )
    parser.add_argument(
        "--pre-close-disturbance-penalty-ad", type=float, default=0.0,
        help="--pre-close-disturbance-penalty, applied only to the 'ad' "
             "network under --two-networks. Default 0.0.",
    )
    parser.add_argument(
        "--pre-close-disturbance-penalty-eh", type=float, default=0.0,
        help="--pre-close-disturbance-penalty, applied only to the 'eh' "
             "network under --two-networks. Default 0.0.",
    )
    parser.add_argument(
        "--file-subset", type=str, default=None,
        help="restrict --stratify-files's round-robin to only these files "
             "(e.g. 'abcd' or 'efgh'). Requires --stratify-files; default "
             "None uses all of FILES. For training two independent networks "
             "split by board half, prefer --two-networks instead -- it runs "
             "a single training loop with automatic per-episode routing "
             "rather than two separate CLI invocations.",
    )
    parser.add_argument(
        "--two-networks", action="store_true",
        help="train two independent ActorCritic policies instead of one -- "
             "'ad' for files a-d, 'eh' for e-h -- in a single training loop. "
             "Every sampled episode is routed to whichever network owns its "
             "half of the board (network_for_xy), so there is no shared "
             "trunk and no cross-region gradient interference between "
             "halves at all. Uses --init-checkpoint-ad/-eh and "
             "--checkpoint-path-ad/-eh instead of --init-checkpoint/"
             "--checkpoint-path; --restrict-file and --file-subset don't "
             "apply (routing is automatic, not file-based sampling).",
    )
    parser.add_argument("--init-checkpoint-ad", type=str, default=None)
    parser.add_argument("--init-checkpoint-eh", type=str, default=None)
    parser.add_argument("--checkpoint-path-ad", type=str, default=None)
    parser.add_argument("--checkpoint-path-eh", type=str, default=None)
    parser.add_argument(
        "--lift-threshold-mode", choices=["absolute", "relative_to_start"], default="relative_to_start",
        help="how --grasp-only's pickup_success is decided (see "
             "run_sim_move's lift_threshold_mode). 'relative_to_start' (default, "
             "as of the 22.5mm-cap line of runs) requires a fixed rise above the "
             "piece's own resting z for that episode; 'absolute' (the original "
             "behaviour) instead checks piece_z against a fixed world-frame "
             "height, which was found to misclassify most of file h's "
             "near-misses as outright failures.",
    )
    parser.add_argument(
        "--gripper-dist-penalty-coef", type=float, default=0.0,
        help="subtract this * piece_to_fixed_jaw_dist_at_close (metres) from the "
             "+-1 reward -- a dense shaping signal for how far the piece sat from "
             "the fixed jaw's tip right before the gripper closed, on top of the "
             "sparse success/fail outcome. Default 0.0: no shaping, reward is "
             "exactly the existing +-1.",
    )
    parser.add_argument(
        "--weight-decay", type=float, default=0.0,
        help="Adam's weight_decay (L2 penalty on all policy parameters, including "
             "log_std). Default 0.0 (PyTorch's own default -- no regularisation). "
             "A small nonzero value pulls weights back toward zero between updates, "
             "potentially damping the kind of post-convergence drift seen in long "
             "runs where a shared, still-exploring policy's weights wander even "
             "after reaching a good solution.",
    )
    parser.add_argument(
        "--arch", choices=["baseline", "separate_trunks", "tip_feature"], default="baseline",
        help="'baseline' (default) is the existing ActorCritic (xy -> offset), "
             "actor and critic sharing one trunk. 'separate_trunks' is "
             "ActorCriticSeparateTrunks: same inputs/outputs, but the actor "
             "and critic each get their own trunk, so a gradient from one "
             "can't move features the other reads -- not compatible with "
             "baseline checkpoints (different parameter names, even though "
             "the input width matches). "
             "'tip_feature' is ActorCriticTipFeature, a separate copy of the "
             "architecture that also takes the DLS planner's baseline "
             "fixed-jaw-tip xyz as input (see tip_feature_xyz) -- a backtest of "
             "whether exposing that planner-geometry signal directly helps. "
             "Implies --planner dls --sim-method inprocess, and uses its own "
             "checkpoint/log files (not compatible with baseline checkpoints: "
             "different input width).",
    )
    args = parser.parse_args()
    if args.planner == "dls" and args.sim_method == "subprocess":
        parser.error("--planner dls is only supported with --sim-method inprocess "
                      "(build_general_xy_lookup.py's own CLI isn't wired to it yet)")
    if args.arch == "tip_feature" and (args.planner != "dls" or args.sim_method != "inprocess"):
        parser.error("--arch tip_feature requires --planner dls --sim-method inprocess")
    if args.stratify_files and args.restrict_file is not None:
        parser.error("--stratify-files and --restrict-file are mutually exclusive")
    if args.file_subset is not None:
        if not args.stratify_files:
            parser.error("--file-subset requires --stratify-files")
        if not set(args.file_subset) <= set(FILES):
            parser.error(f"--file-subset must only contain letters from {FILES!r}")
    if args.two_networks:
        if args.arch != "baseline":
            parser.error("--two-networks is only supported with --arch baseline")
        if args.restrict_file is not None or args.file_subset is not None:
            parser.error("--two-networks routes automatically; --restrict-file/--file-subset don't apply")
        if args.init_checkpoint is not None:
            parser.error("--two-networks uses --init-checkpoint-ad/-eh, not --init-checkpoint")
    return args


if __name__ == "__main__":
    args = parse_args()
    if args.two_networks:
        train_two_networks(
            args.updates, args.batch_size, args.epochs, args.lr,
            sim_method=args.sim_method, seed=args.seed, grasp_only=args.grasp_only,
            log_path=Path(args.log_path) if args.log_path else None, workers=args.workers,
            checkpoint_path_ad=Path(args.checkpoint_path_ad) if args.checkpoint_path_ad else None,
            checkpoint_path_eh=Path(args.checkpoint_path_eh) if args.checkpoint_path_eh else None,
            checkpoint_every=args.checkpoint_every, planner=args.planner,
            init_checkpoint_ad=Path(args.init_checkpoint_ad) if args.init_checkpoint_ad else None,
            init_checkpoint_eh=Path(args.init_checkpoint_eh) if args.init_checkpoint_eh else None,
            stratify_files=args.stratify_files, lift_threshold_mode=args.lift_threshold_mode,
            gripper_dist_penalty_coef=args.gripper_dist_penalty_coef,
            weight_decay=args.weight_decay,
            pre_close_disturbance_penalty_ad=args.pre_close_disturbance_penalty_ad,
            pre_close_disturbance_penalty_eh=args.pre_close_disturbance_penalty_eh,
        )
    elif args.arch == "tip_feature":
        train_tip(
            args.updates, args.batch_size, args.epochs, args.lr,
            seed=args.seed, grasp_only=args.grasp_only,
            log_path=Path(args.log_path) if args.log_path else None, workers=args.workers,
            checkpoint_path=Path(args.checkpoint_path) if args.checkpoint_path else None,
            checkpoint_every=args.checkpoint_every,
            init_checkpoint=Path(args.init_checkpoint) if args.init_checkpoint else None,
            restrict_file=args.restrict_file, lift_threshold_mode=args.lift_threshold_mode,
            gripper_dist_penalty_coef=args.gripper_dist_penalty_coef,
            weight_decay=args.weight_decay,
        )
    else:
        train(
            args.updates, args.batch_size, args.epochs, args.lr,
            sim_method=args.sim_method, seed=args.seed, grasp_only=args.grasp_only,
            log_path=Path(args.log_path) if args.log_path else None, workers=args.workers,
            checkpoint_path=Path(args.checkpoint_path) if args.checkpoint_path else None,
            checkpoint_every=args.checkpoint_every, planner=args.planner,
            init_checkpoint=Path(args.init_checkpoint) if args.init_checkpoint else None,
            restrict_file=args.restrict_file, rescale_checkpoint_cap=args.rescale_checkpoint_cap,
            lift_threshold_mode=args.lift_threshold_mode,
            gripper_dist_penalty_coef=args.gripper_dist_penalty_coef,
            weight_decay=args.weight_decay, separate_trunks=(args.arch == "separate_trunks"),
            stratify_files=args.stratify_files, file_subset=args.file_subset,
            pre_close_disturbance_penalty=args.pre_close_disturbance_penalty,
        )

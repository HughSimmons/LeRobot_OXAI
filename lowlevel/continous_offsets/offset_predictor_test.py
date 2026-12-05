"""Verify offset_predictor.py's in-process sim call against Oliver's real subprocess path.

move_to_click.py's pick_piece() never calls the simulator in-process -- it shells out
to build_general_xy_lookup.py as a subprocess, with piece-type env vars (pick_sim_env)
and EXACT_TRACKING_ENV (zero joint sag/friction: the grasp-offset search plans against
an idealised arm, not the measured real one). This script reproduces that subprocess
call exactly for one fixed test point, then runs offset_predictor.run_episode() in-
process at the same point with the same (default, grid-radius-0) grasp offset, and
prints both outcomes side by side so the two paths can be checked for agreement.

The piece/tracking env vars are set (os.environ) before the lowlevel modules are
imported below, since multisim_chess_fast/board_coordinates read them into
module-level constants at import time -- setting them only for the subprocess call
would leave the in-process path on different (default) settings and make the
comparison unfair.

Needs the pybullet+torch env (IKsim_mj works; same as offset_predictor.py).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

# Matches move_to_click.py's pick_sim_env(piece_type("rook")) -- the only fully-measured
# piece -- plus EXACT_TRACKING_ENV (plan against an idealised, unsagged arm). Must be set
# before importing multisim_chess_fast/board_coordinates (below), which read these into
# module-level constants at import time.
os.environ.update({
    "LOOKUP_GRASP_Z_OFFSET_M": "0.040000",
    "LOOKUP_PIECE_MODEL": "rook_kiri",
    "ROOK_KIRI_COLLISION_MODEL": "banded_hulls",
    "SIM_JOINT_OFFSETS_DEG": "0 0 0 0 0",
    "SIM_JOINT_FRICTION_DEG": "0 0 0 0 0",
})
PIECE_SIM_ENV = {k: os.environ[k] for k in ("LOOKUP_GRASP_Z_OFFSET_M", "LOOKUP_PIECE_MODEL", "ROOK_KIRI_COLLISION_MODEL")}
EXACT_TRACKING_ENV = {k: os.environ[k] for k in ("SIM_JOINT_OFFSETS_DEG", "SIM_JOINT_FRICTION_DEG")}

import numpy as np  # noqa: E402

LOWLEVEL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LOWLEVEL))
from build_general_xy_lookup import DEFAULT_GRASP_OFFSET  # noqa: E402
import multisim_chess_fast as sim  # noqa: E402
from offset_predictor import TARGET_SQUARE, run_episode  # noqa: E402

PICK_GRID_RADIUS = 0  # matches move_to_click.py's PICK_GRID_RADIUS
TEST_SQUARE = "a1"  # known-good far source from the archived board-wide data


def run_probe(cmd: list[str], extra_env: dict[str, str]) -> int:
    """Same subprocess launch as move_to_click.py's run_probe()."""
    env = {**os.environ, **extra_env}
    lerobot_src = str(LOWLEVEL / "lerobot" / "src")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (lerobot_src, env.get("PYTHONPATH")) if p)
    print("running:", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=str(LOWLEVEL), env=env)


def run_subprocess_path(from_xy_world: tuple[float, float], to_xy_world: tuple[float, float]) -> dict:
    board_x, board_y, _ = sim.board_origin
    from_xy_board = (from_xy_world[0] - board_x, from_xy_world[1] - board_y)
    to_xy_board = (to_xy_world[0] - board_x, to_xy_world[1] - board_y)

    output_dir = LOWLEVEL / "continous_offsets" / "output" / f"test_{time.strftime('%Y%m%d-%H%M%S')}"
    cmd = [
        sys.executable, str(LOWLEVEL / "build_general_xy_lookup.py"),
        "--from-xy", f"{from_xy_board[0]:.6f}", f"{from_xy_board[1]:.6f}",
        "--to-xy", f"{to_xy_board[0]:.6f}", f"{to_xy_board[1]:.6f}",
        "--frame", "board",
        "--from-name", TEST_SQUARE, "--to-name", TARGET_SQUARE,
        "--output-dir", str(output_dir),
        "--grid-radius", str(PICK_GRID_RADIUS),
    ]
    code = run_probe(cmd, {**PIECE_SIM_ENV, **EXACT_TRACKING_ENV})
    if code != 0:
        return {"success": False, "error": f"builder exited {code}"}
    lookup_json = output_dir / f"{TEST_SQUARE}_to_{TARGET_SQUARE}.json"
    return json.loads(lookup_json.read_text())


def main() -> None:
    sim.ensure_physics_connected()
    from_xy = sim.location_world_xy(TEST_SQUARE)
    to_xy = sim.location_world_xy(TARGET_SQUARE)

    print("=== subprocess path (exactly as move_to_click.py's pick_piece calls it) ===")
    subprocess_result = run_subprocess_path(from_xy, to_xy)
    sub_metrics = subprocess_result.get("metrics", subprocess_result)
    print(f"success={subprocess_result.get('success')}  "
          f"xy_error={sub_metrics.get('xy_error')}  "
          f"final_tilt_deg={sub_metrics.get('final_tilt_deg')}")

    print("\n=== in-process path (offset_predictor.run_episode, same point, same base offset) ===")
    reward = run_episode(np.array(from_xy, dtype=np.float32), DEFAULT_GRASP_OFFSET)
    print(f"reward={reward:+.0f}  (success if +1)")

    print("\n=== agreement ===")
    sub_success = bool(subprocess_result.get("success"))
    inproc_success = reward > 0
    print(f"subprocess success={sub_success}  in-process success={inproc_success}  "
          f"{'MATCH' if sub_success == inproc_success else 'MISMATCH'}")


if __name__ == "__main__":
    main()

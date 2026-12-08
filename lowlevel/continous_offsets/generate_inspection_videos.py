"""One-off script: replay a handful of episodes sampled during the DLS
--grasp-only training run through the FULL pick-and-place pipeline (not
grasp-only) with video recording, for visual inspection. Not part of the
permanent pipeline.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pybullet as p

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Must match offset_predictor.py's PIECE_SIM_ENV/EXACT_TRACKING_ENV exactly,
# set before importing board_coordinates/multisim_chess_fast (which read these
# into module-level constants at import time) -- otherwise this replay uses a
# different piece model and a non-idealized (nonzero friction/offset) arm than
# training actually ran under, and offsets tuned for training fail here for
# reasons unrelated to the policy itself.
for _key, _value in {
    "LOOKUP_GRASP_Z_OFFSET_M": "0.040000",
    "LOOKUP_PIECE_MODEL": "rook_kiri",
    "ROOK_KIRI_COLLISION_MODEL": "banded_hulls",
    "SIM_JOINT_OFFSETS_DEG": "0 0 0 0 0",
    "SIM_JOINT_FRICTION_DEG": "0 0 0 0 0",
}.items():
    os.environ.setdefault(_key, _value)

from board_coordinates import XYPoint
from build_general_xy_lookup import DEFAULT_PLACE_OFFSET, default_move_steps_for_points, result_is_suitable
from chess_traj import lift_height_for_square
import multisim_chess_fast as sim
from dls_planner_adapter import build_dls_trajectory_override

TARGET_SQUARE = "d6"
OUTPUT_ROOT = Path(__file__).resolve().parent / "output" / "video_inspection_dls_340"

selected = json.loads(Path("/tmp/selected_episodes.json").read_text())

sim.ensure_physics_connected()
target = XYPoint(*sim.location_world_xy(TARGET_SQUARE, board_origin=sim.board_origin))
lift_height = lift_height_for_square(TARGET_SQUARE)

for item in selected:
    label = f"{item['file']}_{item['outcome']}"
    xy = np.array(item["xy"], dtype=float)
    grasp_offset = np.array(item["grasp_offset"], dtype=float)
    start = XYPoint(float(xy[0]), float(xy[1]))
    move_steps, _ = default_move_steps_for_points(start, target, board_origin=sim.board_origin)
    override = build_dls_trajectory_override(start, TARGET_SQUARE, grasp_offset, place_offset=DEFAULT_PLACE_OFFSET)

    out_dir = OUTPUT_ROOT / label
    video_context = sim.create_video_context(out_dir)
    world = sim.setup_sim_world(start)
    try:
        result = sim.run_sim_move(
            world, start, target, grasp_offset,
            place_offset=DEFAULT_PLACE_OFFSET, return_metrics=True,
            record_video=True, video_context=video_context,
            move_steps_per_waypoint=move_steps,
            lift_height=lift_height, placement_lower_steps=10,
            trajectory_override=override,
        )
    finally:
        sim.close_video_context(video_context)
        p.removeState(world["state_id"])

    verified_success = result_is_suitable(result)
    print(
        f"{label}: logged_outcome={item['outcome']} replayed_success={verified_success} "
        f"xy_error={result.get('xy_error')} final_tilt_deg={result.get('final_tilt_deg')} "
        f"-> {out_dir}"
    )
    summary = {
        "logged_outcome": item["outcome"],
        "replayed_success": bool(verified_success),
        "pickup_xy_m": item["xy"],
        "grasp_offset_m": item["grasp_offset"],
        "xy_error": result.get("xy_error"),
        "final_tilt_deg": result.get("final_tilt_deg"),
        "pickup_success": result.get("pickup_success"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, default=float, indent=2))

print(f"\nAll videos written under {OUTPUT_ROOT}")

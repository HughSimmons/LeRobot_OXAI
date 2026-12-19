"""Adapter: plan a pick-and-place move with planner_dls's DLSNullspacePlanner and
package the result as a multisim_chess_fast.run_sim_move(trajectory_override=...)
dict, so offset_predictor.py can select it as an alternative to chess_traj's
pickupmove_traj_with_metrics() without any change to chess_traj.py or
multisim_chess_fast.py -- trajectory_override is an existing seam (see
build_general_xy_lookup.py's build_continuous_donor_bridge_override() for another
producer of the same dict shape).

Collision awareness is off for this first pass: the checker is built with no
pieces (disables piece-obstacle avoidance) and the planner's repulse_margin_m is
set to 0.0 (an existing constructor kwarg that zeroes the nullspace-repulsion
terms in dls_nullspace.py's _plan_dls_transit -- no code edit to planner_dls
needed, and it can be re-enabled later by changing this one value).

chess_traj's GRASP_OFFSET/PLACE_OFFSET are applied in the gripper's local TCP
frame (see chess_traj.xyz_homeref()/grasp_position_error()) -- the same concept
as planner_dls's MoveRequest.pinch_offset_tcp_m. offset_predictor.py only ever
trains grasp_offset (place_offset is fixed), so grasp_offset is passed straight
through as pinch_offset_tcp_m; planner_dls has no separate place-side offset.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

LOWLEVEL = Path(__file__).resolve().parent.parent
if str(LOWLEVEL) not in sys.path:
    sys.path.insert(0, str(LOWLEVEL))

from board_coordinates import XYPoint, DEFAULT_PIECE_TARGET_Z_OFFSET
import multisim_chess_fast as sim
from chess_traj import gripper_angle_open, gripper_angle_closed

from planner_dls import (
    DLSNullspacePlanner,
    MoveRequest,
    SO101Kinematics,
    SceneCollisionChecker,
    plan_move_or_capture,
)
from planner_dls.frames import BoardConfig, SIM_BOARD_CONFIG

# planner_dls is a sandbox copy (code only, no assets/) -- point its kinematics
# at the original planner/'s URDF rather than duplicating mesh/URDF assets.
_ORIGINAL_PLANNER_URDF = (
    LOWLEVEL / "planner" / "assets" / "urdf" / "so101_with_mount_vhacd_gripper.template.urdf"
)

_kin: SO101Kinematics | None = None
_planner: DLSNullspacePlanner | None = None
_planner_board_origin: tuple[float, float, float] | None = None


def current_board_config() -> BoardConfig:
    """BoardConfig matching multisim_chess_fast's resolved board_origin.

    Deliberately NOT planner_dls.frames.SIM_BOARD_CONFIG or
    board_config_from_env(): SIM_BOARD_CONFIG.origin_xyz_m is the old, stale
    (0.25, 0, 0) board origin (pre board-origin-provenance-fix), and
    board_config_from_env()'s fallback -- when no SIM_BOARD_ORIGIN_* env
    override is set, the common case -- is that same stale value, not the
    current DEFAULT_BOARD_ORIGIN. sim.board_origin is already the correct,
    resolved value; build the BoardConfig from it directly.
    """
    return BoardConfig(
        origin_xyz_m=tuple(float(v) for v in sim.board_origin),
        square_size_m=SIM_BOARD_CONFIG.square_size_m,
        slab_half_height_m=SIM_BOARD_CONFIG.slab_half_height_m,
        border_margin_m=SIM_BOARD_CONFIG.border_margin_m,
        name="offset_predictor_dls_adapter",
    )


def _get_kinematics() -> SO101Kinematics:
    global _kin
    if _kin is None:
        _kin = SO101Kinematics(urdf_path=_ORIGINAL_PLANNER_URDF)
    return _kin


def _get_planner() -> DLSNullspacePlanner:
    """Cached planner bound to the current sim.board_origin.

    sim.board_origin is fixed for the lifetime of a training run (set once at
    import time from DEFAULT_BOARD_ORIGIN or the SIM_BOARD_ORIGIN_* env
    override), so caching avoids rebuilding kinematics/planner per episode;
    rebuilt automatically if board_origin ever changes mid-process.
    """
    global _planner, _planner_board_origin
    board_origin = tuple(float(v) for v in sim.board_origin)
    if _planner is None or _planner_board_origin != board_origin:
        board = current_board_config()
        _planner = DLSNullspacePlanner(_get_kinematics(), board, repulse_margin_m=0.0)
        _planner_board_origin = board_origin
    return _planner


def build_dls_trajectory_override(
    start: XYPoint,
    target_square: str,
    grasp_offset: np.ndarray,
    place_offset: np.ndarray | None = None,
) -> dict:
    """Plan start->target_square with the DLS planner; return a dict matching
    run_sim_move()'s trajectory_override contract.

    place_offset is accepted for call-site symmetry with the legacy path but
    unused -- planner_dls's MoveRequest has one pinch_offset_tcp_m shared by
    pick and place, and offset_predictor.py never trains place_offset anyway.
    """
    del place_offset
    kin = _get_kinematics()
    planner = _get_planner()
    board = planner.board
    checker = SceneCollisionChecker(kin, board)  # no pieces -> no obstacle avoidance

    # chess_traj's grasp-contact height is board_origin[2] + DEFAULT_PIECE_TARGET_Z_OFFSET
    # (location_world_xyz()'s z, board_coordinates.py:143) -- confirmed to match the
    # simulated piece's actual rest height exactly. planner_dls's own default
    # grasp_z_above_surface_m heuristic (~56% of piece height) is unrelated to this
    # sim's specific piece geometry and undershoots it by over a centimetre, closing
    # the gripper below the piece instead of around it. Convert that same absolute
    # height into planner_dls's board.surface_z_m-relative convention instead of
    # relying on the default.
    grasp_z_above_surface_m = DEFAULT_PIECE_TARGET_Z_OFFSET - SIM_BOARD_CONFIG.slab_half_height_m

    request = MoveRequest(
        from_target=[float(start.x), float(start.y)],
        to_target=target_square,
        moving_piece_symbol="r",
        pinch_offset_tcp_m=np.asarray(grasp_offset, dtype=np.float64),
        grasp_z_above_surface_m=grasp_z_above_surface_m,
    )
    result = plan_move_or_capture(planner, request, checker, dt_s=1.0 / 240.0)

    # Use waypoints_deg (the sparse ~79-point key-waypoint array), NOT commands_deg
    # (the dense 240 Hz array): run_sim_move's own interpolate_joints() already
    # smooths between sparse waypoints over move_steps_per_waypoint physics steps
    # -- exactly the role commands_deg's dense sampling would otherwise duplicate --
    # and, critically, run_sim_move's gripper state machine (find_release_move_index(),
    # transport-hold force selection) expects an ABRUPT single-step transition
    # between exactly gripper_angle_open/gripper_angle_closed (np.isclose exact
    # match between *adjacent* samples), matching chess_traj's sparse convention.
    # In commands_deg the gripper ramps smoothly over many dense samples and never
    # matches exactly, so release is never detected and the "closed, transport-hold"
    # force stays applied for the rest of the trajectory, dragging the piece instead
    # of releasing it. waypoints_deg already has abrupt transitions (confirmed:
    # gripper_angle_open for the approach, exactly gripper_angle_closed through the
    # close/transit/lower-to-place segments, then the planner's own wider
    # ~28deg release-open) -- only that last value needs patching to
    # gripper_angle_open so the exact-match release check also succeeds.
    movelist = [row.copy() for row in np.asarray(result.waypoints_deg, dtype=np.float64)]
    closeidx = next(
        idx for idx, row in enumerate(movelist) if np.isclose(row[5], gripper_angle_closed)
    )
    open_start = next(
        idx for idx in range(closeidx + 1, len(movelist)) if not np.isclose(movelist[idx][5], gripper_angle_closed)
    )
    for row in movelist:
        if not np.isclose(row[5], gripper_angle_closed):
            row[5] = gripper_angle_open

    # run_sim_move's --grasp-only early-stop treats closeidx+1 as "already lifted
    # off" (multisim_chess_fast.py's lift_waypoint_idx = closeidx + 1, checked
    # against the WORLD-frame PIECE_LIFTED_Z_THRESHOLD a fixed settle-steps later)
    # -- true for chess_traj's own convention, where closeidx+1 retraces almost all
    # the way back up the lowering path in one step. planner_dls's lift_from_pick
    # is instead a smooth ~8-point stroke, so closeidx+1 is only the first, lowest
    # step of that climb -- under --grasp-only the episode ends before the piece
    # (if actually grasped) ever visibly rises, reading as near-total failure even
    # when the full (non-grasp-only) pipeline's longer trajectory succeeds normally.
    # Fix by splicing out the slow intermediate climb: jump straight from the close
    # waypoint to the first subsequent waypoint (still gripper-closed) whose pinch
    # point clears PIECE_LIFTED_Z_THRESHOLD, so closeidx+1 means what the legacy
    # state machine assumes it means, for both --grasp-only and the full pipeline.
    pinch = np.asarray(grasp_offset, dtype=np.float64)
    lift_margin_m = 0.01
    lifted_idx = None
    for idx in range(closeidx + 1, open_start):
        _, pinch_xyz = kin.fk_tcp(movelist[idx][:5].tolist() + [movelist[idx][5]], pinch)
        if pinch_xyz[2] > sim.PIECE_LIFTED_Z_THRESHOLD + lift_margin_m:
            lifted_idx = idx
            break
    if lifted_idx is not None and lifted_idx > closeidx + 1:
        movelist = movelist[: closeidx + 1] + movelist[lifted_idx:]

    traj_metrics = {
        "max_fk_error": 0.0,  # DLS planner solves IK per-waypoint; no chess_traj-style FK-error check applies
        "slow_waypoint_indices": [],
        "release_target_z": float(board.surface_z_m),
        "fk_error_events": [],
        "lower_place_path_bias": None,
        "continuous_donor_bridge": None,
        "dls_planning_time_ms": float(result.planning_time_ms),
        "dls_min_transit_clearance_mm": float(result.min_transit_clearance_mm),
    }
    return {"movelist": movelist, "closeidx": closeidx, "traj_metrics": traj_metrics}


def baseline_fixed_jaw_tip_xyz(start: XYPoint, target_square: str) -> np.ndarray:
    """Fixed-jaw tip's world position (see multisim_chess_fast.FIXED_JAW_TIP_LOCAL_OFFSET)
    at the close waypoint, planned with pinch_offset_tcp_m=0 -- a deterministic
    function of pickup xy alone (the DLS planner's nullspace wrist-roll choice
    rotates smoothly with reach, even at zero grasp offset -- see the board-wide
    direction/magnitude survey this was built to expose as a policy input),
    independent of whatever grasp_offset the policy ends up choosing for that
    episode. Computed purely analytically via planner_dls's own FK -- no PyBullet,
    cheap enough to call once per episode before the action is even sampled.
    """
    override = build_dls_trajectory_override(start, target_square, np.zeros(3))
    q_deg = override["movelist"][override["closeidx"]]
    kin = _get_kinematics()
    T_gripper = kin.fk_all_links_batch(q_deg)["gripper"][0]
    pos = T_gripper[:3, 3]
    R = T_gripper[:3, :3]
    return pos + R @ sim.FIXED_JAW_TIP_LOCAL_OFFSET

"""Side-by-side video of a real click-pick run: the tripod footage beside a PyBullet replay of it.

Reads a run folder written by the click tool (run_click_to_3d.py, k move):
  tripod.mp4                  the tripod camera, filmed from just before the arm moved
  timeline_hardware.json      every command sent to the real arm, with its measured send time
  metadata.json               the clicked from / to points (base frame, mm)
  lookup/<move>.json          the move's piece config
  calibration/calibration.json  the tripod pose on the board (T_board_side) and its lens (K_side)

The replay is a physics sim set up like the lookup builder (multisim_chess_fast.py: board, the
rook_kiri piece with banded hulls, the realistic V-HACD gripper, exact joint tracking), with the
rook placed at the clicked from-point. It is driven with each command's target_deg (the planned URDF
angles, without the sag correction the real arm was sent) at the time the real arm was sent it, so
both sides run on the real arm's clock. It is rendered from the tripod camera's calibrated pose
and lens, so the two views line up.

The tripod video starts before the first logged command (the arm connects and runs its start
bridge first), so the offset between them is found by matching motion: the video's frame-to-frame
change against the real arm's joint speed (from its readings).

Usage (IKsim_mj env, from lowlevel/):
  python click_to_3d_oliver/render_replay_side_by_side.py "real_world_runs/click_picks/SAM runs/<run>" [--out file.mp4]
Writes <run>/side_by_side.mp4 by default.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import imageio
import numpy as np

LOWLEVEL_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LOWLEVEL_DIR))

FPS = 30.0
DT = 1.0 / 240.0  # the sim's step, as the real arm's planned command rate
SQUARE_MM = 42.0  # the real board's square, as metadata.json's square_mm
LEAD_IN_S = 1.0  # video shown before the first logged command
TAIL_S = 1.5  # and after the last
LABEL_H = 34


def setup_env(piece_model: str) -> None:
    """The env the click tool gives the lookup builder (move_to_click.pick_sim_env plus
    EXACT_TRACKING_ENV), set before multisim_chess_fast is imported: it reads them at import."""
    os.environ.setdefault("LOOKUP_PIECE_MODEL", piece_model)
    if piece_model == "rook_kiri":
        os.environ.setdefault("ROOK_KIRI_COLLISION_MODEL", "banded_hulls")
    os.environ.setdefault("SIM_JOINT_OFFSETS_DEG", "0 0 0 0 0")
    os.environ.setdefault("SIM_JOINT_FRICTION_DEG", "0 0 0 0 0")
    # Draw the real board's 42 mm squares (the sim's default is 41.25 mm). Only the board's
    # look and size change; the piece and the arm work in world coordinates.
    os.environ.setdefault("SIM_BOARD_SQUARE_SIZE", f"{SQUARE_MM / 1000:.6f}")


def projection_from_k(K: np.ndarray, width: int, height: int, near: float = 0.01, far: float = 5.0) -> list[float]:
    """OpenGL projection (column-major, as PyBullet wants) for a pinhole camera with intrinsics K."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    P = np.array([
        [2 * fx / width, 0.0, 1.0 - 2 * cx / width, 0.0],
        [0.0, 2 * fy / height, 2 * cy / height - 1.0, 0.0],
        [0.0, 0.0, -(far + near) / (far - near), -2 * far * near / (far - near)],
        [0.0, 0.0, -1.0, 0.0],
    ])
    return P.T.flatten().tolist()


def view_from_pose(T_base_cam_m: np.ndarray) -> list[float]:
    """OpenGL view matrix (column-major) for an OpenCV camera (x right, y down, z forward) at
    T_base_cam_m (camera to world, metres)."""
    R, t = T_base_cam_m[:3, :3], T_base_cam_m[:3, 3]
    gl_from_cv = np.diag([1.0, -1.0, -1.0])  # OpenGL looks down -z with y up
    R_wc = (R @ gl_from_cv).T
    V = np.eye(4)
    V[:3, :3] = R_wc
    V[:3, 3] = -R_wc @ t
    return V.T.flatten().tolist()


def video_motion(path: Path) -> tuple[np.ndarray, list[np.ndarray]]:
    """Every frame of the video, and the mean absolute change from the previous one (grey, blurred),
    over the top half of the frame, where the arm is (the board's near half only adds noise)."""
    cap = cv2.VideoCapture(str(path))
    frames, motion, prev = [], [], None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
        top = frame[: frame.shape[0] // 2]
        grey = cv2.GaussianBlur(cv2.cvtColor(top, cv2.COLOR_BGR2GRAY), (9, 9), 0).astype(np.float32)
        motion.append(0.0 if prev is None else float(np.mean(np.abs(grey - prev))))
        prev = grey
    cap.release()
    return np.array(motion), frames


def arm_speed(times: np.ndarray, readings: np.ndarray) -> np.ndarray:
    """The real arm's joint speed (deg/s, norm over the arm joints) sampled at FPS from t = 0."""
    grid = np.arange(0.0, times[-1], 1.0 / FPS)
    angles = np.column_stack([np.interp(grid, times, readings[:, j]) for j in range(5)])
    speed = np.zeros(len(grid))
    speed[1:] = np.linalg.norm(np.diff(angles, axis=0), axis=1) * FPS
    return speed


def find_offset(motion: np.ndarray, speed: np.ndarray) -> tuple[int, float]:
    """The video frame at which the first logged command was sent: the shift that best correlates
    the video's motion with the arm's speed."""
    def norm(x: np.ndarray) -> np.ndarray:
        # The recorder repeats frames to keep 30 fps, so many frame-to-frame changes are zero:
        # take the max over 4 frames, then smooth over half a second.
        padded = np.pad(x, (3, 0), mode="edge")
        x = np.lib.stride_tricks.sliding_window_view(padded, 4).max(axis=1)
        x = np.convolve(x, np.ones(15) / 15, mode="same")
        return (x - x.mean()) / (x.std() + 1e-9)

    m, s = norm(motion), norm(speed)
    best, best_score = 0, -np.inf
    for shift in range(0, len(m) - len(s) + 1):
        score = float(np.dot(m[shift:shift + len(s)], s)) / len(s)
        if score > best_score:
            best, best_score = shift, score
    return best, best_score


def label(image: np.ndarray, text: str) -> np.ndarray:
    bar = np.full((LABEL_H, image.shape[1], 3), 245, dtype=np.uint8)
    cv2.putText(bar, text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2, cv2.LINE_AA)
    return np.vstack([bar, image])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    run = args.run.resolve()

    meta = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    lookup = json.loads(next((run / "lookup").glob("*.json")).read_text(encoding="utf-8"))
    hardware = json.loads((run / "timeline_hardware.json").read_text(encoding="utf-8"))
    calib = json.loads((run / "calibration" / "calibration.json").read_text(encoding="utf-8"))
    setup_env(lookup["piece_config"].get("piece_model", "rook_kiri"))

    import pybullet as p
    import multisim_chess_fast as sim

    rows = hardware  # one list per field (hardware["fields"] describes them)
    send_t = np.array(rows["t_send_s"], dtype=float)
    targets = np.array(rows["target_deg"], dtype=float)
    readings = np.array(rows["reading_urdf_deg"], dtype=float)
    read_t = np.array(rows["t_read_end_s"], dtype=float)
    end_t = float(read_t[-1])

    # Sync the video to the timeline.
    motion, frames = video_motion(run / "tripod.mp4")
    offset, score = find_offset(motion, arm_speed(read_t, readings))
    print(f"{run.name}: first command at video frame {offset} ({offset / FPS:.2f} s), motion match {score:.2f}")

    # The EGL renderer is much faster than TinyRenderer (even on llvmpipe). It only draws bodies
    # created after it is loaded, so load it before the world is built.
    sim.ensure_physics_connected()
    renderer = p.ER_TINY_RENDERER
    try:
        import importlib.util
        spec = importlib.util.find_spec("eglRenderer")
        if spec is not None and spec.origin and p.loadPlugin(spec.origin, "_eglRendererPlugin") >= 0:
            renderer = p.ER_BULLET_HARDWARE_OPENGL
    except Exception as exc:  # fall back to TinyRenderer
        print(f"EGL renderer not loaded ({exc}); using TinyRenderer")

    # Sim world, with the piece moved to the clicked from-point, and without the debug markers
    # (base origin, base far edge, board centre).
    for marker in ("create_base_origin_marker", "create_base_far_edge_marker", "create_board_center_marker"):
        setattr(sim, marker, lambda *args, **kwargs: None)
    world = sim.setup_sim_world("a1")
    robot, piece = world["robot_id"], world["piece_ids"][0]
    from_xy_m = np.array(meta["from_click"]["base_mm"][:2]) / 1000.0
    _, orn = p.getBasePositionAndOrientation(piece)
    p.resetBasePositionAndOrientation(piece, [*from_xy_m, sim.active_piece_config()["base_z"]], orn)
    p.setTimeStep(DT)

    def drive(target_deg: np.ndarray) -> None:
        q = np.deg2rad(target_deg)
        for traj_idx, sim_idx in enumerate(sim.CONTROL_JOINTS):
            force = 50.0
            angle = q[traj_idx]
            if traj_idx == 5:
                if sim.SIM_GRIPPER_MODEL == "realistic":
                    angle = sim.realistic_gripper_target_rad(angle)
                    force = sim.REALISTIC_GRIPPER_TORQUE_NM
                else:
                    force = sim.GRIPPER_CLOSE_FORCE
            p.setJointMotorControl2(robot, sim_idx, p.POSITION_CONTROL, targetPosition=float(angle), force=force)

    # Start at rest on the first command, as the real arm was after its start bridge.
    for traj_idx, sim_idx in enumerate(sim.CONTROL_JOINTS):
        angle = np.deg2rad(targets[0][traj_idx])
        if traj_idx == 5 and sim.SIM_GRIPPER_MODEL == "realistic":
            angle = sim.realistic_gripper_target_rad(angle)
        p.resetJointState(robot, sim_idx, float(angle), targetVelocity=0.0)
    drive(targets[0])
    for _ in range(240):
        p.stepSimulation()

    # Tripod camera in the base frame: board frame = base frame shifted to the board's corner
    # (the ruler-measured board centre, axes along the base's).
    centre = np.array(meta["from_click"]["board_centre_base_mm"], dtype=float)
    T_base_board = np.eye(4)
    T_base_board[:3, 3] = centre - np.array([4 * SQUARE_MM, 4 * SQUARE_MM, 0.0])
    T_base_cam = T_base_board @ np.array(calib["T_board_side"], dtype=float)
    T_base_cam[:3, 3] /= 1000.0
    height, width = frames[0].shape[:2]
    view = view_from_pose(T_base_cam)
    proj = projection_from_k(np.array(calib["K_side"], dtype=float), width, height)

    def render() -> np.ndarray:
        _, _, rgba, _, _ = p.getCameraImage(width, height, viewMatrix=view, projectionMatrix=proj,
                                            renderer=renderer)
        rgb = np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[:, :, :3]
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    first = max(0, offset - round(LEAD_IN_S * FPS))
    last = min(len(frames) - 1, offset + round((end_t + TAIL_S) * FPS))
    move = lookup.get("move_id", run.name)
    out = args.out or run / "side_by_side.mp4"
    writer = imageio.get_writer(str(out), fps=FPS, codec="libx264", quality=8, macro_block_size=1)
    sim_t, active = 0.0, -1
    step_s = render_s = 0.0
    try:
        for f in range(first, last + 1):
            t = (f - offset) / FPS  # timeline time of this video frame
            t0 = time.perf_counter()
            while sim_t < t - 1e-9 and t > 0:
                latest = int(np.searchsorted(send_t, sim_t + 1e-9, side="right")) - 1
                if latest >= 0 and latest != active:
                    drive(targets[latest])
                    active = latest
                p.stepSimulation()
                sim_t += DT
            t1 = time.perf_counter()
            sim_frame = render()
            step_s += t1 - t0
            render_s += time.perf_counter() - t1
            if (f - first) % 150 == 0:
                print(f"  frame {f - first}/{last - first}: physics {step_s:.0f} s, render {render_s:.0f} s", flush=True)
            left = label(frames[f], f"Real SO101 (tripod)  {move.replace('_click', '').replace('_to_', ' -> ')}")
            right = label(sim_frame, f"PyBullet replay  t = {max(t, 0.0):5.1f} s")
            writer.append_data(cv2.cvtColor(np.hstack([left, right]), cv2.COLOR_BGR2RGB))
    finally:
        writer.close()
        p.disconnect()
    print(f"saved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

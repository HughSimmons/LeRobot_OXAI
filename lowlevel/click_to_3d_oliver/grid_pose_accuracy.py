#!/usr/bin/env python3
"""Offline: does fitting c's pose to every detected board corner beat the 4 clicked corners?

On the saved c calibration (output/sessions/calibration/: wrist.png, stationary.png,
calibration.json) for each view:

1. Detect the inner board corners the click tool snaps to (detect_grid_for_view).
2. Rebuild c's 4-corner pose: project the c square's corners with the saved pose, snap each to
   the nearest detected corner (as the clicks did), solve pose_from_square_corners.
3. Label every detected corner with its board position: project the board lattice with the
   4-corner pose and take the nearest lattice point ("label margin" = that distance / half the
   local corner spacing; below ~0.5 is safe).
4. Fit a pose to all labelled corners (option 1), relabel with it, fit again.

The detected corners are the reference (OpenCV sub-pixel corners, ~0.1-0.3 px). Each is cast
through a pose onto the board plane and compared with its true board position, in mm. Scored:

- 4-corner: every detected corner other than the 4 the pose came from.
- grid, leave-one-out: fit on all corners but one, score that one.
- grid, half-board holdout: fit on one half of the detected corners (split by file and by
  rank, both ways), score the other half: what happens where corners are hidden, e.g. by pieces.

The tripod is also fitted with its measured lens distortion (stationary_intrinsics.yaml
`distortion`), which the click tool currently ignores (it uses K with zero distortion).

Usage (IKsim_mj env, from this folder):
    python grid_pose_accuracy.py [--calib-dir output/sessions/calibration]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from click3d_shared import (
    SQUARE_MM,
    detect_grid_for_view,
    pose_from_square_corners,
    square_corner_points_board,
    square_file_rank,
)

HERE = Path(__file__).resolve().parent
LATTICE = np.array(
    [[i * SQUARE_MM, j * SQUARE_MM, 0.0] for j in range(9) for i in range(9)], dtype=np.float64
)
SNAP_PX = 12.0


def stationary_distortion(path: Path) -> np.ndarray:
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    dist = fs.getNode("distortion").mat()
    fs.release()
    return np.asarray(dist, dtype=np.float64).reshape(-1)


def to_rt(T_board_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """board->camera rvec, tvec from a camera-in-board pose."""
    R_cb = T_board_cam[:3, :3].T
    t_cb = -R_cb @ T_board_cam[:3, 3]
    return cv2.Rodrigues(R_cb)[0], t_cb


def from_rt(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    R_cb = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))[0]
    T = np.eye(4)
    T[:3, :3] = R_cb.T
    T[:3, 3] = -R_cb.T @ np.asarray(tvec, dtype=np.float64).reshape(3)
    return T


def project(T_board_cam, pts, K, dist):
    rvec, tvec = to_rt(T_board_cam)
    return cv2.projectPoints(pts, rvec, tvec, K, dist)[0].reshape(-1, 2)


def cast_to_board(T_board_cam, px, K, dist) -> np.ndarray:
    """Pixels -> board-plane (z = 0) points, mm."""
    norm = cv2.undistortPoints(px.reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    rays = np.c_[norm, np.ones(len(norm))] @ T_board_cam[:3, :3].T
    origin = T_board_cam[:3, 3]
    s = -origin[2] / rays[:, 2]
    return origin + rays * s[:, None]


def fit(obj, img, K, dist, init: np.ndarray | None = None) -> np.ndarray:
    if init is not None:
        rvec, tvec = to_rt(init)
        ok, rvec, tvec = cv2.solvePnP(obj, img.reshape(-1, 1, 2), K, dist, rvec, tvec.reshape(3, 1),
                                      useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    else:
        ok, rvec, tvec = cv2.solvePnP(obj, img.reshape(-1, 1, 2), K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise RuntimeError("solvePnP failed")
    return from_rt(rvec, tvec)


def label(T, detected, K, dist):
    """Nearest lattice point per detected corner, with its label margin."""
    proj = project(T, LATTICE, K, dist)
    d = np.linalg.norm(detected[:, None, :] - proj[None, :, :], axis=2)
    idx = d.argmin(axis=1)
    near = d[np.arange(len(detected)), idx]
    # Local spacing: distance from the chosen lattice point's projection to its nearest neighbour.
    pd = np.linalg.norm(proj[:, None, :] - proj[None, :, :], axis=2)
    np.fill_diagonal(pd, np.inf)
    spacing = pd.min(axis=1)[idx]
    margin = near / (spacing / 2.0)
    keep = margin < 0.5
    # Two corners on one lattice point: drop both.
    vals, counts = np.unique(idx[keep], return_counts=True)
    dup = set(vals[counts > 1])
    keep &= np.array([i not in dup for i in idx])
    return idx, margin, keep


def err_mm(T, px, obj, K, dist) -> np.ndarray:
    return np.linalg.norm(cast_to_board(T, px, K, dist)[:, :2] - obj[:, :2], axis=1)


def stats(e: np.ndarray) -> dict:
    e = np.asarray(e)
    if e.size == 0:
        return {"n": 0}
    return {"n": int(e.size), "mean": round(float(e.mean()), 2), "median": round(float(np.median(e)), 2),
            "p90": round(float(np.percentile(e, 90)), 2), "max": round(float(e.max()), 2)}


def by_distance(e, obj, centre) -> dict:
    r = np.linalg.norm(obj[:, :2] - centre, axis=1)
    out = {}
    for lo, hi in ((0, 60), (60, 120), (120, 400)):
        sel = (r >= lo) & (r < hi)
        if sel.any():
            out[f"{lo}-{hi} mm"] = stats(e[sel])
    return out


def evaluate_view(name, image, K, dist_tool, dist_fit, T_saved, square, restrict):
    grid, source = detect_grid_for_view(image, restrict_to_board=restrict)
    if grid is None and restrict:
        # The tool's board gate can fail with pieces on; labelling below rejects off-board hits.
        grid, source = detect_grid_for_view(image, restrict_to_board=False)
        source += " (ungated: gated detection failed)"
    if grid is None:
        return {"view": name, "error": "no corners detected"}
    det = np.asarray(grid, dtype=np.float64).reshape(-1, 2)

    # c's 4 clicks: the square's corners as the saved pose sees them, snapped to detections.
    sq_obj = square_corner_points_board(square)
    sq_proj = project(T_saved, sq_obj, K, dist_tool)
    d = np.linalg.norm(sq_proj[:, None] - det[None], axis=2)
    click_idx = d.argmin(axis=1)
    snapped = d[np.arange(4), click_idx] < SNAP_PX
    clicks = np.where(snapped[:, None], det[click_idx], sq_proj)
    T4 = pose_from_square_corners(clicks, square, K, upright=(name == "tripod"))
    if T4 is None:
        return {"view": name, "error": "4-corner pose rejected"}
    shift_mm = float(np.linalg.norm(T4[:3, 3] - T_saved[:3, 3]))

    idx, margin, keep = label(T4, det, K, dist_tool)
    px, obj = det[keep], LATTICE[idx[keep]]
    centre = sq_obj[:, :2].mean(axis=0)
    is_click = np.zeros(len(det), dtype=bool)
    is_click[click_idx[snapped]] = True
    others = ~is_click[keep]

    result = {
        "view": name,
        "corners_detected": int(len(det)),
        "grid_source": source,
        "labelled": int(keep.sum()),
        "label_margin_4corner": {"median": round(float(np.median(margin)), 3), "max": round(float(margin.max()), 3)},
        "clicks_snapped": int(snapped.sum()),
        "rebuilt_vs_saved_camera_mm": round(shift_mm, 2),
    }
    e4 = err_mm(T4, px[others], obj[others], K, dist_tool)
    result["4corner"] = {"all": stats(e4), "by_distance_from_square": by_distance(e4, obj[others], centre)}
    # The pose c actually saved (from your clicks, which may not have snapped), on every corner.
    es = err_mm(T_saved, px, obj, K, dist_tool)
    result["saved_pose"] = {"all": stats(es), "by_distance_from_square": by_distance(es, obj, centre)}

    variants = {"grid (tool's lens model)": dist_tool}
    if dist_fit is not None:
        variants["grid + measured distortion"] = dist_fit
    for vname, dist in variants.items():
        Tg = fit(obj, px, K, dist, init=T4)
        idx2, margin2, keep2 = label(Tg, det, K, dist)  # relabel with the better pose
        px2, obj2 = det[keep2], LATTICE[idx2[keep2]]
        Tg = fit(obj2, px2, K, dist, init=Tg)
        in_sample = err_mm(Tg, px2, obj2, K, dist)
        loo = np.array([
            err_mm(fit(np.delete(obj2, i, 0), np.delete(px2, i, 0), K, dist, init=Tg),
                   px2[i:i + 1], obj2[i:i + 1], K, dist)[0]
            for i in range(len(px2))
        ])
        halves = []
        for axis in (0, 1):
            mid = np.median(obj2[:, axis])
            for side in (obj2[:, axis] <= mid, obj2[:, axis] > mid):
                train, test = side, ~side
                if train.sum() < 6 or test.sum() == 0:
                    continue
                Th = fit(obj2[train], px2[train], K, dist, init=Tg)
                halves.append(err_mm(Th, px2[test], obj2[test], K, dist))
        reproj = np.linalg.norm(project(Tg, obj2, K, dist) - px2, axis=1)
        result[vname] = {
            "labelled": int(keep2.sum()),
            "label_margin": {"median": round(float(np.median(margin2)), 3), "max": round(float(margin2.max()), 3)},
            "reproj_px_rms": round(float(np.sqrt((reproj ** 2).mean())), 2),
            "in_sample": stats(in_sample),
            "leave_one_out": {"all": stats(loo), "by_distance_from_square": by_distance(loo, obj2, centre)},
            "half_board_holdout": stats(np.concatenate(halves)) if halves else {"n": 0},
            "camera_moved_vs_4corner_mm": round(float(np.linalg.norm(Tg[:3, 3] - T4[:3, 3])), 1),
        }
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--calib-dir", type=Path, default=HERE / "output" / "sessions" / "calibration")
    ap.add_argument("--stationary-intrinsics", type=Path, default=HERE / "bundle" / "stationary_intrinsics.yaml")
    ap.add_argument("--out", type=Path, default=HERE / "output" / "grid_pose_accuracy.json")
    args = ap.parse_args()

    calib = json.loads((args.calib_dir / "calibration.json").read_text())
    square = calib["square"]
    zero = np.zeros(5)
    results = [
        evaluate_view("wrist", cv2.imread(str(args.calib_dir / "wrist.png")),
                      np.asarray(calib["K_wrist"]), zero, None,
                      np.asarray(calib["T_board_wrist"]), square, restrict=False),
        evaluate_view("tripod", cv2.imread(str(args.calib_dir / "stationary.png")),
                      np.asarray(calib["K_side"]), zero, stationary_distortion(args.stationary_intrinsics),
                      np.asarray(calib["T_board_side"]), square, restrict=True),
    ]
    out = {"calibration": str(args.calib_dir), "square": square, "square_mm": SQUARE_MM, "views": results}
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Read-only: compare the calibration stored IN the servos with orange_follower_arm.json.

Opens the port with configure=False and calibrate=False (no torque change, nothing written),
reads Homing_Offset, Min/Max_Position_Limit, Present_Position (raw ticks), Torque_Enable,
Status, Load and Temperature for every motor, prints them beside the calibration file and
flags mismatches, then closes the port. Nothing is moved and nothing is written.

    python check_servo_calibration.py            # uses paths.SO101_PORT / SO101_ID
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

LOWLEVEL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LOWLEVEL))
import paths  # noqa: E402

CAL = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower" / f"{paths.SO101_ID}.json"
MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def main() -> int:
    cal = json.loads(CAL.read_text())
    follower = paths.connect_so101_hardware(calibrate=False, configure=False)
    bus = follower.bus
    try:
        rows = {}
        for name in ("Homing_Offset", "Min_Position_Limit", "Max_Position_Limit", "Present_Position",
                     "Torque_Enable", "Status", "Present_Load", "Present_Temperature"):
            rows[name] = {m: bus.read(name, m, normalize=False) for m in MOTORS}
    finally:
        follower.bus.disconnect(disable_torque=False)
    print(f"calibration file: {CAL}")
    print(f"{'motor':14s} {'homing srv/file':>16s} {'min srv/file':>13s} {'max srv/file':>13s} "
          f"{'raw pos':>7s} {'deg (file cal)':>14s} torque status load temp")
    bad = False
    for m in MOTORS:
        c = cal[m]
        h, lo, hi = rows["Homing_Offset"][m], rows["Min_Position_Limit"][m], rows["Max_Position_Limit"][m]
        mid = (c["range_min"] + c["range_max"]) / 2
        deg = (rows["Present_Position"][m] - mid) * 360 / 4095
        mism = (h != c["homing_offset"]) or (lo != c["range_min"]) or (hi != c["range_max"])
        bad |= mism
        print(f"{m:14s} {h:>7d}/{c['homing_offset']:<8d} {lo:>5d}/{c['range_min']:<7d} {hi:>5d}/{c['range_max']:<7d} "
              f"{rows['Present_Position'][m]:>7d} {deg:>14.1f} {rows['Torque_Enable'][m]:>6} {rows['Status'][m]:>6} "
              f"{rows['Present_Load'][m]:>4} {rows['Present_Temperature'][m]:>4}{'   <-- MISMATCH' if mism else ''}")
    print("\nservo calibration MATCHES the file" if not bad else
          "\nservo calibration does NOT match the file (see MISMATCH rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

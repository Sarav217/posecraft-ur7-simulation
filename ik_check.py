"""
ik_check.py - offline test of kinematics.py (free, no Cyberwave connection).

Checks:
  1. FK at zero joints gives a sensible tool position.
  2. HOME_Q is above the table and clear of it.
  3. Top-down IK reaches every part location and every bin, at several yaws,
     and FK of the answer lands back on the target (round-trip error).
Run:  .venv\\Scripts\\python.exe ik_check.py
"""

import math

import numpy as np

import config
from kinematics import Arm, top_down_rotation, make_T

arm = Arm()

T0 = arm.fk(np.zeros(6))
print("FK at zero joints, TCP at", np.round(T0[:3, 3], 3))

Th = arm.fk(np.array(config.HOME_Q))
print("HOME TCP at", np.round(Th[:3, 3], 3), "| collision:", arm.collision_reason(np.array(config.HOME_Q)))

targets = {
    "bracket": (0.55, 0.12, 0.7625), "gear": (0.68, -0.08, 0.761), "shaft": (0.50, -0.10, 0.759),
    "housing": (0.72, 0.15, 0.77), "unknown": (0.60, -0.22, 0.78),
    "bin metal": (0.45, 0.45, 0.82), "bin housing": (0.45, -0.45, 0.82), "bin reject": (0.85, 0.45, 0.82),
}
fails = 0
for name, (x, y, z) in targets.items():
    for yaw in (0.0, 0.65, -1.1, math.pi / 2):
        for dz, label in ((config.APPROACH_HEIGHT, "pre"), (0.0, "grasp")):
            goal = make_T(top_down_rotation(yaw), [x, y, z + dz])
            q = arm.ik(goal)
            if q is None:
                fails += 1
                print(f"  FAIL {name:12s} yaw={yaw:+.2f} {label}")
                continue
            err = np.linalg.norm(arm.fk(q)[:3, 3] - goal[:3, 3]) * 1000
            col = arm.collision_reason(q, allow_low_tcp=True)
            if err > 2 or col:
                fails += 1
                print(f"  BAD  {name:12s} yaw={yaw:+.2f} {label} err={err:.1f}mm {col}")
print("IK failures:", fails, "of", len(targets) * 8)

"""
grip_plan.py - joint moves for one part at a chosen grip height, with a smooth swing.

plan(part, grip_z, swing_steps) -> (joint targets, swing steps, lower steps)
The part is carried and released lower by the same amount it is gripped lower,
and the bin heading that turns the joints least is used.
"""
import json
import numpy as np
from pick_any import BINS, BIN_TOP_Z, CHOICES, _solve
from pick_any_check_layout import LAYOUT
from ur7_poses import UR7, UR7_URDF_FILE, SAG_COMP

OLD_GRIP_Z = {"bracket": 0.795, "gear": 0.795, "shaft": 0.825, "housing": 0.795, "unknown": 0.805}


def steps(a, b, n, ease=False):
    a, b, t = np.array(a, float), np.array(b, float), np.arange(1, n + 1) / n
    if ease:
        t = t * t * (3 - 2 * t)                      # slow start and slow stop
    return [(a + (b - a) * x).round(4).tolist() for x in t]


def plan(part, grip_z, swing_steps=18, turn_deg=0):
    robot = UR7(UR7_URDF_FILE)
    p = dict(json.load(open("pick_plans.json"))["plans"][part]["joints"])
    slot = json.load(open("slotted_drops.json"))["slots"].get(part, (0, 0))
    xy, bxy = LAYOUT[part][:2], np.add(BINS[CHOICES[part]["bin"]], slot)
    T = robot.fk(p["grasp"])
    yaw = float(np.arctan2(T[1, 0], T[0, 0]) + np.radians(turn_deg))   # finger heading (turn_deg = extra turn)
    if turn_deg:
        p["approach"] = _solve(robot, xy, OLD_GRIP_Z[part] + 0.25, yaw, p["approach"])
    p["pre_grasp"] = _solve(robot, xy, grip_z + 0.12, yaw, p["approach"])
    p["grasp"] = _solve(robot, xy, grip_z + SAG_COMP, yaw, p["pre_grasp"])
    p["lift"] = _solve(robot, xy, grip_z + 0.15, yaw, p["grasp"])
    if None in (p["pre_grasp"], p["grasp"], p["lift"]):
        raise ValueError(f"{part}: no safe reach at grip height {grip_z}")
    low, best = grip_z - OLD_GRIP_Z[part], None
    for y in np.radians(range(-180, 181, 15)):
        a = _solve(robot, bxy, BIN_TOP_Z + 0.20 + low, y, p["lift"])
        b = a and _solve(robot, bxy, BIN_TOP_Z + 0.06 + low + SAG_COMP, y, a)
        if b:
            move = np.abs(np.subtract(a, p["lift"]))
            cost = float(move.max() + 0.01 * move.sum())
            if best is None or cost < best[0]:
                best = (cost, a, b)
    _, p["above_bin"], p["drop"] = best
    return p, steps(p["lift"], p["above_bin"], swing_steps, ease=True), steps(p["above_bin"], p["drop"], 6)

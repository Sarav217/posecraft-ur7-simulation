"""
grasp_ur7.py - turn a measured bracket pose into UR7 joint targets.

Same rules as ur7_poses.py (tool straight down, fingers close across the
35 mm side, same heights), but for the position and heading the camera
measured instead of the fixed scene numbers.
"""
import math
import numpy as np

from ur7_poses import (GRASP_TCP_Z, SAG_COMP, SEEDS, TCP_OFFSET, PAD_HALF, TABLE_TOP_Z,
                       tool_down)

HEIGHTS = {"pre_grasp": GRASP_TCP_Z + 0.12,      # TCP heights (m), as in ur7_poses.TARGETS
           "grasp": GRASP_TCP_Z + SAG_COMP,
           "lift": GRASP_TCP_Z + 0.15}


def plan_from_pose(arm, xy, yaw, seed=None):
    """Joint targets (rad) for pre_grasp, grasp, lift, or None if unreachable/unsafe.

    The gripper may approach from either side (a box is symmetric), so pick
    the finger heading that needs the least wrist_3 turn from the seed.
    """
    best = None
    for flip in (0.0, math.pi):
        tool_yaw = yaw + math.pi / 2 + flip          # fingers close across the short side
        plan, s = {}, seed
        for name, tcp_z in HEIGHTS.items():
            q = arm.ik(tool_down(xy, tcp_z + TCP_OFFSET, tool_yaw), ([s] if s is not None else []) + SEEDS)
            if q is None:
                plan = None; break
            T = arm.fk(q)
            tcp_z_real = (T[:3, 3] + T[:3, 2] * TCP_OFFSET)[2]
            if not arm.clear_of_table(q) or tcp_z_real - PAD_HALF < TABLE_TOP_Z + 0.003:
                plan = None; break
            plan[name], s = [round(float(v), 4) for v in q], q
        if plan is None:
            continue
        turn = abs(plan["grasp"][5] - (seed[5] if seed is not None else 0.0))
        if best is None or turn < best[0]:
            best = (turn, plan)
    return best[1] if best else None

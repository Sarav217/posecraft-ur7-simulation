"""
grasp.py - turn a 6D part pose into a ranked list of executable grasps.

For each part we generate candidates:
  * fingers close across the part's MID axis (narrow side), and across the
    LONG axis as a fallback, each at yaw and yaw+180 deg (wrist can choose)
  * flat parts (tilt < 20 deg): straight top-down approach
  * tilted parts (20-45 deg): approach along the top-surface normal
  * > 45 deg: not graspable from above -> reported, sent to recovery
A candidate is kept only if:
  * the part fits in the gripper (width + margin <= 85 mm)
  * the target is inside the arm's reach ring
  * IK solves pre-grasp, grasp and lift, within joint limits
  * no arm link point dips into the table (collision gate)
  * the straight-line approach can be interpolated without IK jumps
Candidates are scored (narrow width, small wrist rotation, close to arm) and
the best comes first; recovery simply walks down the list.
"""

import math
from dataclasses import dataclass

import numpy as np

import config
from kinematics import Arm, make_T, top_down_rotation, tilted_rotation, wrap

WIDTH_MARGIN = 0.012


@dataclass
class Grasp:
    part_label: str
    yaw: float
    width: float
    approach: str                    # "top-down" or "normal"
    T_grasp: np.ndarray
    path_in: list                    # joint waypoints: pre-grasp -> grasp
    path_out: list                   # joint waypoints: grasp -> lift
    score: float

    def summary(self):
        p = self.T_grasp[:3, 3]
        return (f"{self.approach:8s} yaw={math.degrees(self.yaw):+6.1f} width={self.width * 1000:4.0f}mm "
                f"at ({p[0]:.3f},{p[1]:.3f},{p[2]:.3f}) score={self.score:.2f}")


def linear_path(arm, T_from, T_to, q_seed, steps=config.LINEAR_STEPS):
    """IK along a straight Cartesian line; None if any step fails or jumps."""
    qs, q = [], q_seed
    for t in np.linspace(0, 1, steps):
        T = T_from.copy()
        T[:3, 3] = T_from[:3, 3] + (T_to[:3, 3] - T_from[:3, 3]) * t
        q_new = arm.ik(T, seed=q)
        if q_new is None:
            return None
        if q is not None and np.max(np.abs(wrap(q_new - q))) > 0.6:   # elbow/wrist flip
            return None
        qs.append(q_new)
        q = q_new
    return qs


def plan_grasps(arm: Arm, part, q_now, max_candidates=4):
    """Ranked, IK- and collision-checked grasps for one detected part."""
    if part.tilt > config.MAX_TILT_FOR_GRASP:
        return []
    r = math.hypot(part.centre[0] - config.ARM_BASE_XYZ[0], part.centre[1] - config.ARM_BASE_XYZ[1])
    if not (config.MIN_REACH <= r <= config.MAX_REACH):
        return []

    long_, mid, short = part.dims
    # Grip height: the finger pads only need ~15 mm of the part, so grip at
    # most 15 mm below its top (or mid-height if thinner). This never drives
    # the fingers into whatever the part may be lying on, even when the
    # stacking estimate is wrong. And never closer than 6 mm to the table.
    grasp_z = part.top_z - min(0.015, max(0.004, (part.top_z - part.centre[2])))
    grasp_z = max(grasp_z, config.TABLE_TOP_Z + 0.006)
    flat = part.tilt < config.MAX_TILT_FOR_TOPDOWN

    options = []
    for closing_axis, width in ((1, mid), (0, long_)):           # close across mid first
        if width + WIDTH_MARGIN > config.GRIPPER_MAX_OPENING:
            continue
        axis = part.R[:, closing_axis]
        base_yaw = math.atan2(axis[1], axis[0])                    # finger opening direction
        for flip in (0.0, math.pi):
            options.append((wrap([base_yaw + flip])[0], width, closing_axis))

    grasps = []
    for yaw, width, closing_axis in options:
        Rg = top_down_rotation(yaw) if flat else tilted_rotation(yaw, part.normal)
        p = np.array([part.centre[0], part.centre[1], grasp_z])
        T_grasp = make_T(Rg, p)
        approach_dir = -Rg[:, 2]                                   # back out along the tool axis
        T_pre = make_T(Rg, p + approach_dir * config.APPROACH_HEIGHT)
        T_lift = make_T(top_down_rotation(yaw), p + np.array([0, 0, config.LIFT_HEIGHT]))

        q_pre = arm.ik(T_pre, seed=q_now)
        if q_pre is None or arm.collision_reason(q_pre):
            continue
        path_in = linear_path(arm, T_pre, T_grasp, q_pre)
        if path_in is None or any(arm.collision_reason(q, allow_low_tcp=True) for q in path_in):
            continue
        path_out = linear_path(arm, T_grasp, T_lift, path_in[-1])
        if path_out is None:
            continue

        wrist_turn = abs(wrap([path_in[-1][5] - q_now[5]])[0])
        score = (1.0 - width / config.GRIPPER_MAX_OPENING) * 0.5 \
            + (1.0 - wrist_turn / math.pi) * 0.3 \
            + (1.0 - r / config.MAX_REACH) * 0.1 \
            + (0.1 if closing_axis == 1 else 0.0)
        grasps.append(Grasp(part.label, yaw, width, "top-down" if flat else "normal",
                            T_grasp, path_in, path_out, score))
        if len(grasps) >= max_candidates:
            break
    grasps.sort(key=lambda g: -g.score)
    return grasps


def plan_place(arm: Arm, bin_name, q_now, yaw, slot=0):
    """Joint path from lift pose to above the bin and down to release height.

    `slot` spreads parts inside a bin (small offsets) so they don't stack.
    """
    bx, by = config.BINS[bin_name]
    offsets = [(0, 0), (0.05, 0.05), (-0.05, 0.05), (0.05, -0.05), (-0.05, -0.05)]
    # only slots inside the reach ring; start from the requested one
    slots = [o for o in offsets[slot % 5:] + offsets[:slot % 5]
             if config.MIN_REACH + 0.02 < math.hypot(bx + o[0], by + o[1]) < config.MAX_REACH - 0.02]
    for off in slots:
        path = _place_at(arm, np.array([bx + off[0], by + off[1], config.TABLE_TOP_Z + config.PLACE_HEIGHT]),
                         q_now, yaw)
        if path is not None:
            return path
    return None


def _place_at(arm, p, q_now, yaw):
    for y in (yaw, yaw + math.pi / 2, 0.0):
        T_above = make_T(top_down_rotation(y), p + [0, 0, config.APPROACH_HEIGHT])
        T_drop = make_T(top_down_rotation(y), p)
        q_above = arm.ik(T_above, seed=q_now)
        if q_above is None or arm.collision_reason(q_above):
            continue
        down = linear_path(arm, T_above, T_drop, q_above, steps=4)
        if down is None:
            continue
        return [q_above] + down
    return None

"""
pick_any.py - pick ANY part the user chooses, guided by its 6D pose.

How it works (pure maths, no network - so it can be tested offline):
  1. The overhead RGB-D camera (RealSense D455) looks down at the table.
     perception.detect_parts() turns its depth image into 3D points and
     returns every part with a full 6D pose (x, y, z + roll/pitch from the
     top-surface plane + yaw from the long axis) and a size-based label.
  2. find_part() picks the detection that matches the part the user chose.
  3. plan_pick() turns that 6D pose into UR7 joint targets:
        * boxes: fingers close across the narrow side, turned to the part's yaw
        * round parts (gear, unknown cylinder): any heading works, so we use
          the one that needs the least wrist turn
        * grasp height from the part's measured top, never so low that the
          fingertips hit the table
        * drop above the bin that part type belongs in
  4. The robot runs: pre-grasp -> grasp -> close -> lift -> over bin ->
     lower -> open -> home (see pick_part.py for the Cyberwave SDK run).

Part names the user can choose: see CHOICES below.
"""
import math

import numpy as np

import config
import perception
from ur7_poses import (GRASP_TCP_Z, PAD_HALF, SAG_COMP, SEEDS, TABLE_TOP_Z, TCP_OFFSET,
                       tool_down)

# ---- what the user can choose -> what perception calls it -> where it goes
CHOICES = {
    "bracket": {"label": "l_bracket",      "bin": "metal",   "scene_id": "part-bracket"},
    "gear":    {"label": "gear_blank",     "bin": "metal",   "scene_id": "part-gear"},
    "shaft":   {"label": "hex_shaft",      "bin": "metal",   "scene_id": "part-shaft"},
    "housing": {"label": "sensor_housing", "bin": "housing", "scene_id": "part-housing"},
    "unknown": {"label": "unknown",        "bin": "reject",  "scene_id": "part-unknown"},
}

# Bin drop centres (x, y). The housing bin moved from (0.40, -0.45), which the
# UR7 cannot reach from its pedestal, to (0.82, 0.45) on the UR7's side.
BINS = {"metal": (0.27, 0.45), "housing": (0.82, 0.45), "reject": (0.52, 0.40)}
BIN_TOP_Z = 0.76

GRIPPER_OPENING = 0.085        # Robotiq 2F-85 maximum gap (m)
ROUND_RATIO = 0.85             # mid/long above this = round from above (any heading)
HOME = [-1.8226, -1.57, 1.57, -1.57, -1.57, 0.0]
PARK = [1.319, -1.57, 1.57, -1.57, -1.57, 0.0]      # arm turned away: camera sees the table


# How each known part rests on the table, seen by the overhead depth camera:
# (footprint long, footprint short, height above the table) in metres.
# Height is measured directly by depth, so it separates parts whose sorted
# sizes look alike (e.g. the upright unknown cylinder vs the sensor housing).
RESTING = {
    "l_bracket":      (0.090, 0.035, 0.050),
    "gear_blank":     (0.045, 0.045, 0.055),     # dia 45 x 55 gear blank, lying flat
    "hex_shaft":      (0.018, 0.018, 0.100),     # standing upright
    "sensor_housing": (0.050, 0.045, 0.040),
}


def classify_resting(part):
    """Relabel a detected part from footprint + measured height.

    Sets part.label / part.confidence in place and returns the part.
    """
    h = part.top_z - TABLE_TOP_Z
    dims = list(part.dims)
    dims.remove(min(dims, key=lambda d: abs(d - h)))     # the vertical extent
    measured = np.array([max(dims), min(dims), h])
    best, err = "unknown", 1e9
    for name, spec in RESTING.items():
        e = float(np.max(np.abs(measured - np.array(spec))))
        if e < err:
            best, err = name, e
    conf = max(0.0, 1.0 - err / (2 * config.DIM_TOLERANCE))
    part.label, part.confidence = (best, conf) if conf >= config.MIN_CLASS_CONFIDENCE else ("unknown", conf)
    return part


MIN_PART_HEIGHT = 0.013      # bin pads are 10 mm tall - ignore anything lower
PICK_ZONE = (0.25, 1.0, -0.15, 0.27)   # x0, x1, y0, y1 - reachable table area, bins excluded


def plausible(part):
    """Drop slivers (a side wall seen edge-on) and flat things like bin pads."""
    return (part.top_z - TABLE_TOP_Z > MIN_PART_HEIGHT and min(part.dims[:2]) > 0.008
            and part.tilt < math.radians(60))


def scan(depth, vfov_deg, cam_pos, cam_R=None):
    """Overhead depth image -> every part on the table with its 6D pose + label.

    depth: HxW metres from the overhead depth camera; cam_pos: its position.
    """
    parts = perception.detect_parts(
        depth, vfov_deg=vfov_deg, cam_pos=cam_pos,
        cam_R=config.OVERHEAD_CAM_R if cam_R is None else cam_R,  # x right, y down, z into scene
        zone=PICK_ZONE, min_z=TABLE_TOP_Z + 0.006, max_z=TABLE_TOP_Z + 0.12)
    return [classify_resting(p) for p in parts if plausible(p)]


def find_part(parts, choice):
    """The detected Part that matches the user's choice, or None.

    If several parts carry the same label, take the most confident one.
    """
    want = CHOICES[choice]["label"]
    hits = [p for p in parts if p.label == want]
    return max(hits, key=lambda p: p.confidence) if hits else None


def grasp_heading(part):
    """Finger-closing heading (rad) and whether any heading would do.

    perception gives R with columns = long, mid, short axis. The fingers
    must close across the mid axis (the narrow side seen from above).
    """
    long_, mid, _ = part.dims
    if mid / long_ > ROUND_RATIO:          # round or square from above
        return None, True
    return part.yaw + math.pi / 2, False


def grasp_tcp_z(part):
    """TCP (middle of the finger pads) height for this part.

    The flat pads are 4 cm long; centre them 2.5 cm under the part's top,
    but never lower than GRASP_TCP_Z (the fingertips would hit the table).
    """
    # The slim "unknown" cylinder pivots in the fingers when held near its top
    # (see unknown_fix.py), so grip it 5 cm down instead.
    if part.label == "unknown":
        return max(TABLE_TOP_Z + 0.025, part.top_z - 0.050)
    return max(GRASP_TCP_Z, part.top_z - 0.025)


def _solve(arm, xy, tcp_z, yaw, seed):
    """One straight-down IK solve with the safety checks; joints or None."""
    q = arm.ik(tool_down(xy, tcp_z + TCP_OFFSET, yaw), ([seed] if seed is not None else []) + SEEDS)
    if q is None:
        return None
    T = arm.fk(q)
    tcp = T[:3, 3] + T[:3, 2] * TCP_OFFSET
    if not arm.clear_of_table(q) or tcp[2] - PAD_HALF < TABLE_TOP_Z + 0.003:
        return None
    return [round(float(v), 4) for v in q]


def plan_pick(arm, part, choice, seed=None, slot=(0.0, 0.0)):
    """6D pose -> dict of joint targets (rad), or (None, reason).

    slot: (dx, dy) metres from the bin centre to drop at, so several parts
    sorted into the same bin land side by side instead of on top of each other.
    """
    if part.dims[1] > GRIPPER_OPENING - 0.01:
        return None, f"{choice} is {part.dims[1]*1000:.0f} mm across - too wide for the gripper"
    if part.tilt > config.MAX_TILT_FOR_TOPDOWN:
        return None, f"{choice} is tilted {math.degrees(part.tilt):.0f} deg - top-down grasp unsafe"
    seed = HOME if seed is None else seed
    heading, any_heading = grasp_heading(part)
    if any_heading:                       # try headings, keep the one with the least wrist turn
        candidates = [math.radians(a) for a in range(-90, 91, 30)]
    else:                                 # a box looks the same turned 180 deg
        candidates = [heading, heading + math.pi]
    xy, tcp = part.centre[:2], grasp_tcp_z(part)
    # approach: high above the part, so the swing from home never sweeps the table
    heights = {"approach": tcp + 0.25, "pre_grasp": tcp + 0.12, "grasp": tcp + SAG_COMP,
               "lift": tcp + 0.15}
    best = None
    for yaw in candidates:
        plan, s = {}, seed
        for name, z in heights.items():
            q = _solve(arm, xy, z, yaw, s)
            if q is None:
                plan = None
                break
            plan[name], s = q, q
        if plan is None:
            continue
        turn = abs(plan["grasp"][5] - seed[5])
        if best is None or turn < best[0]:
            best = (turn, plan)
    if best is None:
        return None, f"no safe reach for {choice} at ({xy[0]:.2f}, {xy[1]:.2f})"
    plan = best[1]
    # Bin moves: same heading as the grasp, so the wrist does not spin with the part.
    bxy = np.add(BINS[CHOICES[choice]["bin"]], slot)
    tool_yaw = math.atan2(*reversed(np.array(arm.fk(plan["grasp"])[:2, 0])))
    for name, z in (("above_bin", BIN_TOP_Z + 0.20), ("drop", BIN_TOP_Z + 0.06 + SAG_COMP)):
        q = None
        for yaw in (tool_yaw, tool_yaw + math.pi, 0.0):
            q = _solve(arm, bxy, z, yaw, plan["lift"] if name == "above_bin" else plan["above_bin"])
            if q is not None:
                break
        if q is None:
            return None, f"no safe reach for the {CHOICES[choice]['bin']} bin"
        plan[name] = q
    plan["home"], plan["park"] = HOME, PARK
    return plan, "ok"

"""
unknown_fix.py - steadier pick for the slim "unknown" cylinder (30 mm wide, 80 mm tall).

Why: it was gripped near its top, so the fast swing made it pivot up to 90 deg in
the fingers; it was then set down leaning and could topple out of the red bin.
Now: grip 2.5 cm lower (0.780 m), swing in 18 small eased steps (slow start and
stop) and use the bin heading that turns the joints least.

Updates "unknown" in pick_plans.json and slotted_drops.json (run after
slotted_drops.py) and writes ops_unknown_fix.json for cw_edit_workflow_graph.
Run:  python unknown_fix.py
"""
import json
import numpy as np
from build_selector_workflow import arm as arm_node, wait, UR7 as UR7_TWIN, JOINTS
from pick_any import BINS, BIN_TOP_Z, _solve
from ur7_poses import UR7, UR7_URDF_FILE, SAG_COMP

GRIP_Z, SWING_STEPS = 0.780, 18
XY = (0.86, 0.10)                                   # where the camera measured the part

robot = UR7(UR7_URDF_FILE)
data, slots = json.load(open("pick_plans.json")), json.load(open("slotted_drops.json"))
p = data["plans"]["unknown"]["joints"]
T = robot.fk(p["grasp"])
yaw = float(np.arctan2(T[1, 0], T[0, 0]))           # same finger heading as before


def steps(a, b, n, ease=False):
    t = np.arange(1, n + 1) / n
    if ease:
        t = t * t * (3 - 2 * t)
    return [(np.array(a) + (np.array(b) - np.array(a)) * x).round(4).tolist() for x in t]


p["pre_grasp"] = _solve(robot, XY, GRIP_Z + 0.12, yaw, p["approach"])
p["grasp"] = _solve(robot, XY, GRIP_Z + SAG_COMP, yaw, p["pre_grasp"])
p["lift"] = _solve(robot, XY, GRIP_Z + 0.15, yaw, p["grasp"])
low = GRIP_Z - 0.805                                # held lower, so carried and released lower too
best = None
for y in np.radians(range(-180, 181, 15)):
    a = _solve(robot, BINS["reject"], BIN_TOP_Z + 0.20 + low, y, p["lift"])
    b = a and _solve(robot, BINS["reject"], BIN_TOP_Z + 0.06 + low + SAG_COMP, y, a)
    if b:
        turn = float(np.max(np.abs(np.subtract(a, p["lift"]))) + 0.01 * np.sum(np.abs(np.subtract(a, p["lift"]))))
        if best is None or turn < best[0]:
            best = (turn, a, b)
_, p["above_bin"], p["drop"] = best
swing, lower = steps(p["lift"], p["above_bin"], SWING_STEPS, ease=True), steps(p["above_bin"], p["drop"], 6)
slots["parts"]["unknown"] = {"swing": swing, "lower": lower}
json.dump(data, open("pick_plans.json", "w"), indent=1)
json.dump(slots, open("slotted_drops.json", "w"), indent=1)

ops = []


def update(label, qs):
    for i, q in enumerate(qs, 1):
        name = f"unknown: {label}" + ("" if i == len(qs) else f" step {i}/{len(qs)}")
        ops.append({"op": "update_node_parameters", "node": name, "parameters": {
            "positions": {j: round(float(v), 4) for j, v in zip(JOINTS, q)}, "twin_uuid": UR7_TWIN}})


update("Pre-grasp (12 cm above part)", steps(p["approach"], p["pre_grasp"], 3))
update("Lower fingers around part", steps(p["pre_grasp"], p["grasp"], 3))
update("Lift 15 cm", steps(p["grasp"], p["lift"], 6))
update("Swing over bin", [swing[0]] + swing[-5:])   # old step 1 stays 1, old 2-6 become 14-18
update("Lower into bin", lower)
update("Raise out of bin", [lower[3], lower[1], swing[-1]])
extra = []
for i in range(2, 14):                              # new steps 2-13 go in between
    extra += [wait(0.25, f"swing {i - 1}/18"), arm_node(f"unknown: Swing over bin step {i}/18", swing[i - 1])]
ops.append({"op": "insert_nodes", "after": "unknown: Swing over bin step 1/6",
            "rewire": "insert_before_downstream", "nodes": extra})
for old, new in zip(range(1, 6), (1, 14, 15, 16, 17)):
    ops.append({"op": "rename_node", "node": f"unknown: Swing over bin step {old}/6",
                "name": f"unknown: Swing over bin step {new}/18"})
json.dump(ops, open("ops_unknown_fix.json", "w"), separators=(",", ":"))
print(len(ops), "operations;", {k: p[k] for k in ("grasp", "lift", "above_bin", "drop")})

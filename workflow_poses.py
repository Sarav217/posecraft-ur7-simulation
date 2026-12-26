"""
workflow_poses.py - joint targets (radians) for the Cyberwave "POSECRAFT Pick
Cycle" workflow, computed with this project's own perception + IK on the
scene layout (Cyberwave's cloud IK does not converge for this arm, so the
workflow sends joint values instead of Cartesian targets).
Run:  .venv\\Scripts\\python.exe workflow_poses.py
"""
import json
import math

import config
import perception
import synth
from grasp import plan_grasps, plan_place
from kinematics import Arm, q_to_dict

arm = Arm()
cell = synth.FakeCell(arm, seed=0, scene="cyberwave", slip_first=False)
parts = perception.detect_parts(cell.depth())
part = next(p for p in parts if p.label == "l_bracket")
print("target:", part.summary())
g = plan_grasps(arm, part, cell.q)[0]
print("grasp :", g.summary())
place = plan_place(arm, "metal", g.path_out[-1], g.yaw)
poses = {
    "home": config.HOME_Q,
    "pre_grasp": g.path_in[0],
    "grasp": g.path_in[-1],
    "lift": g.path_out[-1],
    "above_bin": place[0],
    "drop": place[-1],
}
out = {}
for name, q in poses.items():
    d = {k: round(v, 4) for k, v in q_to_dict(q).items()}
    out[name] = d
    tcp = arm.fk(q)[:3, 3]
    print(f"{name:10s} tcp=({tcp[0]:.3f},{tcp[1]:.3f},{tcp[2]:.3f}) deg=" +
          str([round(math.degrees(v), 1) for v in q]) + f" collision={arm.collision_reason(q, allow_low_tcp=True)}")
json.dump(out, open("workflow_poses.json", "w"), indent=1)

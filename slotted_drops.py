"""
slotted_drops.py - new bin-drop joint targets for the parts that share the metal bin.

Bracket, gear and shaft all go to the 22 x 22 cm metal bin. Dropping all three
on its centre lets the tall shaft land on the gear (seen in the MuJoCo re-run),
so each part gets its own corner (SLOT). Only the "Swing over bin" and
"Lower into bin" moves change; approach / grasp / lift stay as they are.

Run:  python slotted_drops.py <mujoco_scene.xml>
Writes slotted_drops.json: for each part, the 6 swing steps and 6 lower steps
(joint angles in radians, same interpolation the workflow builder uses).
"""
import json, sys
import numpy as np, mujoco
from pick_any import plan_pick, find_part, scan, PARK
from ur7_poses import UR7, UR7_URDF_FILE

SLOT = {"bracket": (0.045, 0.045), "gear": (-0.045, -0.045), "shaft": (0.045, -0.045)}
UR7P = "7d7ab587d8cd46f7ba8d82c31146d60f__"
DEPTH_CAM = "60d367a383bc4206a6f430e2d83cafef__depth_camera"
JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
          "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]

m = mujoco.MjModel.from_xml_path(sys.argv[1])
m.vis.global_.offwidth, m.vis.global_.offheight = 848, 480
d = mujoco.MjData(m)
for j, v in zip(JOINTS, PARK):                       # arm parked, out of the camera's view
    d.qpos[m.joint(UR7P + j).qposadr[0]] = v
    d.ctrl[m.actuator(UR7P + j + "_position").id] = v
for _ in range(500):
    mujoco.mj_step(m, d)
r = mujoco.Renderer(m, 480, 848); r.enable_depth_rendering(); r.update_scene(d, camera=DEPTH_CAM)
cid = m.camera(DEPTH_CAM).id
parts = scan(r.render().copy(), float(m.cam_fovy[cid]), d.cam_xpos[cid].copy())

old = json.load(open("pick_plans.json"))["plans"]
arm, out = UR7(UR7_URDF_FILE), {}
for k, slot in SLOT.items():
    plan, why = plan_pick(arm, find_part(parts, k), k, slot=slot)
    assert plan is not None, why
    same = max(np.max(np.abs(np.subtract(plan[n], old[k]["joints"][n]))) for n in ("approach", "grasp", "lift"))
    print(f"{k}: grasp moves differ from the workflow's by {same:.4f} rad (should be ~0)")
    lift, above, drop = map(np.array, (plan["lift"], plan["above_bin"], plan["drop"]))
    out[k] = {"swing": [(lift + (above - lift) * i / 6).round(4).tolist() for i in range(1, 7)],
              "lower": [(above + (drop - above) * i / 6).round(4).tolist() for i in range(1, 7)]}
json.dump({"joints": JOINTS, "slots": SLOT, "parts": out}, open("slotted_drops.json", "w"), indent=1)
print("wrote slotted_drops.json")

"""
local_pick_check.py - free, offline dry run of the UR7 + 2F-85 pick cycle.

Loads the MuJoCo scene exported from Cyberwave (cw_export_mujoco_scene),
drives the arm through ur7_poses.json, closes the gripper on the L-bracket
and reports where the bracket ends up. No Cyberwave connection, no credits.

Run:  python -I local_pick_check.py <path-to-mujoco_scene.xml>
"""
import json, sys, os
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
UR7 = "7d7ab587d8cd46f7ba8d82c31146d60f__"          # twin uuid prefixes in the export
GRIP = "6665dad24128415c857bd76c0c32a56a__"
BRACKET = "procedural__part_bracket__0"

poses = json.load(open(os.path.join(HERE, "ur7_poses.json")))
joints, P = poses["joints"], poses["poses_rad"]
m = mujoco.MjModel.from_xml_path(sys.argv[1])
d = mujoco.MjData(m)
arm_act = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, UR7 + j + "_position") for j in joints]
grip_act = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, GRIP + "finger_motor")
bracket = m.body(BRACKET).id

# start at home, gripper open
for a, j, v in zip(arm_act, joints, P["home"]):
    d.qpos[m.joint(UR7 + j).qposadr[0]] = v
    d.ctrl[a] = v
mujoco.mj_forward(m, d)

def move(name, seconds):
    """Glide the arm to a named pose (straight line in joint space)."""
    start = np.array([d.ctrl[a] for a in arm_act]); goal = np.array(P[name])
    steps = int(seconds / m.opt.timestep)
    for k in range(steps):
        s = min(1.0, (k + 1) / (0.7 * steps))          # move for 70 %, then settle
        for a, v in zip(arm_act, start + (goal - start) * s):
            d.ctrl[a] = v
        mujoco.mj_step(m, d)

def gripper(target, seconds=1.5):
    d.ctrl[grip_act] = target
    for _ in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)

def report(step):
    print(f"{step:22s} bracket at {np.round(d.xpos[bracket], 3)}")

report("start")
for name, t in [("look", 3), ("pre_grasp", 3), ("grasp", 3)]:
    move(name, t)
report("fingers around part")
gripper(poses["gripper_closed"])
report("gripper closed")
for name, t in [("lift", 3), ("above_bin", 4), ("drop", 3)]:
    move(name, t)
    report(f"after {name}")
gripper(poses["gripper_open"])
move("home", 4)
report("released, arm home")
z = d.xpos[bracket][2]
xy = d.xpos[bracket][:2]
in_bin = np.linalg.norm(xy - np.array([0.27, 0.45])) < 0.12
print("RESULT:", "PICKED AND PLACED IN BIN" if in_bin else "NOT IN BIN")

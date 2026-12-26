"""
drop_diag.py - free offline test: which release problem leaves the bracket on
the metal bin's rim (seen on the platform at about x 0.38, y 0.52)?

Runs the workflow up to "lowered into bin", then tries different releases.
Run:  python drop_diag.py <mujoco_scene.xml>
"""
import json, math, sys
import numpy as np, mujoco

UR7P = "7d7ab587d8cd46f7ba8d82c31146d60f__"; GRIP = "6665dad24128415c857bd76c0c32a56a__"
m = mujoco.MjModel.from_xml_path(sys.argv[1])
P = json.load(open("ur7_poses.json")); J = P["joints"]; Q = P["poses_rad"]
A = [m.actuator(UR7P + j + "_position").id for j in J]; GA = m.actuator(GRIP + "finger_motor").id
b = m.body("procedural__part_bracket__0").id
PARK = [Q["home"][0] + math.pi, -1.57, 1.57, -1.57, -1.57, 0.0]

def run(open_to=0.0, wait_after_open=1.5, retreat=False, gripper_speed=None, report_hold=False):
    if gripper_speed: m.actuator_gainprm[GA, 0] = gripper_speed
    d = mujoco.MjData(m); cur = np.array(Q["home"])
    for a, j, v in zip(A, J, Q["home"]): d.qpos[m.joint(UR7P + j).qposadr[0]] = v; d.ctrl[a] = v
    def wait(s):
        for _ in range(int(s / m.opt.timestep)): mujoco.mj_step(m, d)
    def go(q, steps=1, settle=3):
        nonlocal cur
        q = np.array(q)
        for k in range(1, steps + 1):
            for a, v in zip(A, cur + (q - cur) * k / steps): d.ctrl[a] = v
            if k < steps: wait(0.25)
        wait(settle); cur = q
    go(Q["look"]); go(Q["pre_grasp"], settle=4); go(Q["grasp"])
    d.ctrl[GA] = 0.8; wait(2)
    go(Q["lift"], 6); go(Q["above_bin"], 6, 4); go(Q["drop"], 6)
    held = d.xpos[b].copy()
    d.ctrl[GA] = open_to; wait(wait_after_open)
    if retreat: go(Q["above_bin"], 6, 1)
    go(Q["home"], 1, 4); go(PARK, 1, 4)
    return held, d.xpos[b].copy()

cases = [("normal release (offline baseline)", {}),
         ("gripper opens only half (0.4)", {"open_to": 0.4}),
         ("gripper opens only a little (0.6)", {"open_to": 0.6}),
         ("gripper never opens", {"open_to": 0.8}),
         ("only 0.3 s before going home", {"wait_after_open": 0.3}),
         ("half open + retreat straight up first", {"open_to": 0.4, "retreat": True}),
         ("little open + retreat straight up first", {"open_to": 0.6, "retreat": True})]
for name, kw in cases:
    held, end = run(**kw)
    inbin = np.linalg.norm(end[:2] - [0.27, 0.45]) < 0.09
    print(f"{name:42s} held at {np.round(held, 3)} -> ends {np.round(end, 3)}  in bin={inbin}")

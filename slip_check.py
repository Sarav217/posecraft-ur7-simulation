"""
slip_check.py - free offline test of how securely the gripper holds the bracket.

Runs pick -> lift -> swing -> 4 s hold over bin (as the workflow does) and
reports whether / when the bracket slips out, for several settings.
Run:  python slip_check.py <mujoco_scene.xml>
"""
import json, sys
import numpy as np, mujoco

UR7P = "7d7ab587d8cd46f7ba8d82c31146d60f__"; GRIP = "6665dad24128415c857bd76c0c32a56a__"
P = json.load(open("ur7_poses.json")); J = P["joints"]; Q = P["poses_rad"]

def trial(noslip=10, kp=100.0, force=5.0, grasp_drop=0.0, hold=4.0, close_to=0.8):
    m = mujoco.MjModel.from_xml_path(sys.argv[1])
    m.opt.noslip_iterations = noslip
    A = [m.actuator(UR7P + j + "_position").id for j in J]; GA = m.actuator(GRIP + "finger_motor").id
    m.actuator_gainprm[GA, 0] = kp; m.actuator_biasprm[GA, 1] = -kp
    m.actuator_forcerange[GA] = [-force, force]
    b = m.body("procedural__part_bracket__0").id
    tcp = m.body(GRIP + "robotiq_85_base_link").id if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, GRIP + "robotiq_85_base_link") >= 0 else None
    d = mujoco.MjData(m); cur = np.array(Q["home"])
    for a, j, v in zip(A, J, Q["home"]): d.qpos[m.joint(UR7P + j).qposadr[0]] = v; d.ctrl[a] = v
    kn = m.joint(GRIP + "robotiq_85_left_knuckle_joint").qposadr[0]
    t = [0.0]
    def wait(s):
        for _ in range(int(s / m.opt.timestep)): mujoco.mj_step(m, d)
    def go(q, steps=1, settle=3):
        nonlocal cur
        q = np.array(q)
        for k in range(1, steps + 1):
            for a, v in zip(A, cur + (q - cur) * k / steps): d.ctrl[a] = v
            if k < steps: wait(0.25)
        wait(settle); cur = q
    go(Q["look"]); go(Q["pre_grasp"], settle=4)
    g = np.array(Q["grasp"]); go(g)
    d.ctrl[GA] = close_to; wait(2)
    go(Q["lift"], 6); go(Q["above_bin"], 6, 0)
    # hold over the bin, watching the knuckle (fully closed = lost the part)
    lost = None
    for i in range(int(hold / 0.05)):
        wait(0.05)
        if d.qpos[kn] > 0.79 and lost is None: lost = (i + 1) * 0.05
    return d.qpos[kn], lost, d.xpos[b][2]

for name, kw in [("as offline (noslip 10)", {}),
                 ("cloud-like (no noslip)", {"noslip": 0}),
                 ("no noslip, hold 1 s", {"noslip": 0, "hold": 1.0}),
                 ("no noslip, grip force 20", {"noslip": 0, "force": 20.0, "kp": 400.0}),
                 ("no noslip, grip force 10", {"noslip": 0, "force": 10.0, "kp": 200.0})]:
    kpos, lost, z = trial(**kw)
    print(f"{name:28s} knuckle {kpos:.3f}  bracket z {z:.3f}  slipped after {lost if lost else '-'} s of hold")

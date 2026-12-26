"""
grasp_height_sweep.py - free offline test: which grasp height gives a secure hold?

For each grasp TCP height it solves IK, then in MuJoCo does grasp -> close ->
lift -> swing -> 4 s hold over the bin and checks:
  * do the fingertips touch the table?   (bad: scrapes / jams)
  * where on the bracket do the pads press? (want the middle, not the top edge)
  * is the bracket still held after the hold? (knuckle < 0.79 = still gripping)
Run twice per height: with noslip (old offline setting) and without (worst case).
Run:  python grasp_height_sweep.py <mujoco_scene.xml>
"""
import json, math, sys
import numpy as np, mujoco
from ur7_poses import UR7, UR7_URDF_FILE, tool_down, TCP_OFFSET, SEEDS, BRACKET_XY, BRACKET_YAW

UR7P = "7d7ab587d8cd46f7ba8d82c31146d60f__"; GRIP = "6665dad24128415c857bd76c0c32a56a__"
P = json.load(open("ur7_poses.json")); J = P["joints"]; Q = P["poses_rad"]
arm = UR7(UR7_URDF_FILE); yaw = BRACKET_YAW + math.pi / 2

def trial(grasp_q, noslip):
    m = mujoco.MjModel.from_xml_path(sys.argv[1]); m.opt.noslip_iterations = noslip
    A = [m.actuator(UR7P + j + "_position").id for j in J]; GA = m.actuator(GRIP + "finger_motor").id
    bg = m.geom("procedural__part_bracket__0_collision").id; tg = m.geom("procedural__pick_table__0_collision").id
    fingers = {m.body(GRIP + n).id for n in ["robotiq_85_left_finger_tip_link", "robotiq_85_right_finger_tip_link",
                                             "robotiq_85_left_inner_knuckle_link", "robotiq_85_right_inner_knuckle_link",
                                             "robotiq_85_left_finger_link", "robotiq_85_right_finger_link"]
               if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, GRIP + n) >= 0}
    kn = m.joint(GRIP + "robotiq_85_left_knuckle_joint").qposadr[0]
    d = mujoco.MjData(m); cur = np.array(Q["home"])
    for a, j, v in zip(A, J, Q["home"]): d.qpos[m.joint(UR7P + j).qposadr[0]] = v; d.ctrl[a] = v
    table_hit = [0.0]
    def wait(s):
        for _ in range(int(s / m.opt.timestep)):
            mujoco.mj_step(m, d)
            for i in range(d.ncon):
                c = d.contact[i]
                if tg in (c.geom1, c.geom2) and (m.geom_bodyid[c.geom1] in fingers or m.geom_bodyid[c.geom2] in fingers):
                    table_hit[0] = max(table_hit[0], -c.dist)
    def go(q, steps=1, settle=3):
        nonlocal cur
        q = np.array(q)
        for k in range(1, steps + 1):
            for a, v in zip(A, cur + (q - cur) * k / steps): d.ctrl[a] = v
            if k < steps: wait(0.25)
        wait(settle); cur = q
    go(Q["look"]); go(Q["pre_grasp"], settle=4); go(grasp_q)
    d.ctrl[GA] = 0.8; wait(2)
    pad_z = [d.contact[i].pos[2] for i in range(d.ncon)
             if bg in (d.contact[i].geom1, d.contact[i].geom2) and tg not in (d.contact[i].geom1, d.contact[i].geom2)]
    go(Q["lift"], 6); go(Q["above_bin"], 6, 0); wait(4)
    return table_hit[0], (min(pad_z), max(pad_z)) if pad_z else None, d.qpos[kn] < 0.79

for tcp_z in [float(v) for v in sys.argv[2].split(",")]:
    q = arm.ik(tool_down(BRACKET_XY, tcp_z + TCP_OFFSET, yaw), [Q["grasp"]] + SEEDS)
    row = f"grasp TCP z {tcp_z:.3f}: "
    for ns in [int(v) for v in sys.argv[3].split(",")]:
        hit, pads, held = trial(q, ns)
        pz = f"pads z {pads[0]:.4f}-{pads[1]:.4f}" if pads else "no pad contact"
        row += f"| noslip={ns:2d} {pz} table-pen {hit*1000:.1f}mm held={held} "
    print(row, flush=True)

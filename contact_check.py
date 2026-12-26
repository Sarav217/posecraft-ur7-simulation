"""contact_check.py - list the finger/bracket contacts right after the gripper closes (free, offline)."""
import json, sys
import numpy as np, mujoco
UR7P = "7d7ab587d8cd46f7ba8d82c31146d60f__"; GRIP = "6665dad24128415c857bd76c0c32a56a__"
P = json.load(open("ur7_poses.json")); J = P["joints"]; Q = P["poses_rad"]
m = mujoco.MjModel.from_xml_path(sys.argv[1]); m.opt.noslip_iterations = int(sys.argv[2])
A = [m.actuator(UR7P + j + "_position").id for j in J]; GA = m.actuator(GRIP + "finger_motor").id
bg = m.geom("procedural__part_bracket__0_collision").id; b = m.body("procedural__part_bracket__0").id
d = mujoco.MjData(m)
for a, j, v in zip(A, J, Q["home"]): d.qpos[m.joint(UR7P + j).qposadr[0]] = v; d.ctrl[a] = v
def wait(s):
    for _ in range(int(s / m.opt.timestep)): mujoco.mj_step(m, d)
for p in ["look", "pre_grasp", "grasp"]:
    for a, v in zip(A, Q[p]): d.ctrl[a] = v
    wait(3)
d.ctrl[GA] = 0.8; wait(2)
print("bracket centre", np.round(d.xpos[b], 4), "top z", round(d.xpos[b][2] + 0.0125, 4))
for i in range(d.ncon):
    c = d.contact[i]
    if bg in (c.geom1, c.geom2):
        o = c.geom2 if c.geom1 == bg else c.geom1
        f = np.zeros(6); mujoco.mj_contactForce(m, d, i, f)
        print(f"  {m.geom(o).name or m.body(m.geom_bodyid[o]).name:60s} z {c.pos[2]:.4f} normal {np.round(c.frame[:3],2)} Fn {f[0]:.2f}")
for nm in ["robotiq_85_left_finger_tip_link", "robotiq_85_right_finger_tip_link"]:
    bid = m.body(GRIP + nm).id
    print(nm, "pos", np.round(d.xpos[bid], 4))
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == bid and m.geom_contype[g]:
            print("   geom", g, "type", m.geom_type[g], "size", np.round(m.geom_size[g], 4), "world z", round(d.geom_xpos[g][2], 4))

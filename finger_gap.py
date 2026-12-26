"""finger_gap.py - gap between the two closed fingertips at each height (free, offline)."""
import json, sys
import numpy as np, mujoco
UR7P = "7d7ab587d8cd46f7ba8d82c31146d60f__"; GRIP = "6665dad24128415c857bd76c0c32a56a__"
P = json.load(open("ur7_poses.json")); J = P["joints"]; Q = P["poses_rad"]
m = mujoco.MjModel.from_xml_path(sys.argv[1])
A = [m.actuator(UR7P + j + "_position").id for j in J]; GA = m.actuator(GRIP + "finger_motor").id
d = mujoco.MjData(m)
for a, j, v in zip(A, J, Q["home"]): d.qpos[m.joint(UR7P + j).qposadr[0]] = v; d.ctrl[a] = v
def wait(s):
    for _ in range(int(s / m.opt.timestep)): mujoco.mj_step(m, d)
for p in ["look", "pre_grasp", "grasp"]:
    for a, v in zip(A, Q[p]): d.ctrl[a] = v
    wait(3)
d.ctrl[GA] = 0.8; wait(2)
def verts(gname):
    g = gname
    mid = m.geom_dataid[g]; a = m.mesh_vertadr[mid]; n = m.mesh_vertnum[mid]
    v = m.mesh_vert[a:a + n]
    return d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T
L = verts(25); R = verts(31)
axis = (R.mean(0) - L.mean(0)); axis[2] = 0; axis /= np.linalg.norm(axis)
print("knuckle", round(d.qpos[m.joint(GRIP + 'robotiq_85_left_knuckle_joint').qposadr[0]], 3),
      " left tip joint", round(d.qpos[m.joint(GRIP + 'robotiq_85_left_finger_tip_joint').qposadr[0]], 3),
      " right tip joint", round(d.qpos[m.joint(GRIP + 'robotiq_85_right_finger_tip_joint').qposadr[0]], 3))
for z0 in np.arange(0.750, 0.830, 0.005):
    sl = lambda V: V[(V[:, 2] >= z0) & (V[:, 2] < z0 + 0.005)]
    l, r = sl(L), sl(R)
    if len(l) and len(r):
        gap = (r @ axis).min() - (l @ axis).max()
        print(f"  z {z0:.3f}-{z0+0.005:.3f}: gap between pads {gap*1000:6.1f} mm")
print("bracket width across the grip: 35 mm, bracket spans z 0.749-0.774")

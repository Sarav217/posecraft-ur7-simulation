"""
physics_check.py - free offline physics audit of the exported POSECRAFT scene.

1. REST TEST: arm parked at home, nothing commanded. Every loose part should
   stay put. Reports parts that move (overlaps at load, bad contacts).
2. WORKFLOW TEST: replays the workflow the way Cyberwave runs it - same
   targets, same waits, and the 5 in-between waypoints on loaded moves.
   Reports where the bracket goes.

Run:  python physics_check.py <mujoco_scene.xml>
"""
import json, sys, numpy as np, mujoco

UR7 = "7d7ab587d8cd46f7ba8d82c31146d60f__"
GRIP = "6665dad24128415c857bd76c0c32a56a__"
m = mujoco.MjModel.from_xml_path(sys.argv[1])
P = json.load(open("ur7_poses.json")); J = P["joints"]; Q = P["poses_rad"]
A = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, UR7 + j + "_position") for j in J]
GA = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, GRIP + "finger_motor")
parts = [m.body(i).name for i in range(m.nbody) if m.body(i).name.startswith("procedural__part_")]

def fresh():
    d = mujoco.MjData(m)
    for a, j, v in zip(A, J, Q["home"]):
        d.qpos[m.joint(UR7 + j).qposadr[0]] = v; d.ctrl[a] = v
    mujoco.mj_forward(m, d)
    return d

# ---- 1. rest test
d = fresh()
start = {p: d.xpos[m.body(p).id].copy() for p in parts}
pen = [(m.body(m.geom_bodyid[d.contact[i].geom1]).name, m.body(m.geom_bodyid[d.contact[i].geom2]).name, d.contact[i].dist)
       for i in range(d.ncon) if d.contact[i].dist < -0.001]
print("REST TEST - overlaps deeper than 1 mm at load:")
for a, b, dist in sorted(set((a, b, round(x, 4)) for a, b, x in pen)):
    print(f"   {a.replace('procedural__',''):28s} x {b.replace('procedural__',''):28s} {dist*1000:6.1f} mm")
peak = {p: 0.0 for p in parts}
for k in range(int(5 / m.opt.timestep)):
    mujoco.mj_step(m, d)
    for p in parts:
        peak[p] = max(peak[p], np.linalg.norm(d.xpos[m.body(p).id] - start[p]))
print("REST TEST - how far each part moved in 5 s with nothing touching it:")
for p in parts:
    print(f"   {p.replace('procedural__',''):24s} max {peak[p]*1000:7.1f} mm  final {np.round(d.xpos[m.body(p).id],3)}")

# ---- 2. snap test (workflow order and waits)
d = fresh()
b = m.body("procedural__part_bracket__0").id
cur = list(Q["home"])
def arm(q, steps=1):
    """Like the workflow: steps-1 in-between targets 0.25 s apart, then the final one."""
    global cur
    for k in range(1, steps + 1):
        for a, c, v in zip(A, cur, q): d.ctrl[a] = c + (v - c) * k / steps
        if k < steps: wait(0.25)
    cur = list(q)
def wait(s, tag=None):
    vmax = 0
    for _ in range(int(s / m.opt.timestep)):
        mujoco.mj_step(m, d); vmax = max(vmax, np.linalg.norm(d.cvel[b][3:]))
    if tag: print(f"   {tag:24s} bracket {np.round(d.xpos[b],3)}  peak speed {vmax:5.2f} m/s")
SMOOTH = 6   # the workflow now has 5 in-between waypoints on loaded moves
print("WORKFLOW TEST - steps as Cyberwave sends them (smoothed loaded moves):")
wait(4, "home")
d.ctrl[GA] = 0; wait(1.5, "gripper open")
arm(Q["look"]); wait(3, "look pose")
arm(Q["pre_grasp"]); wait(4, "pre-grasp")
arm(Q["grasp"]); wait(3, "lowered to part")
d.ctrl[GA] = 0.8; wait(2, "gripper closed")
arm(Q["lift"], SMOOTH); wait(3, "lift")
arm(Q["above_bin"], SMOOTH); wait(4, "over bin")
arm(Q["drop"], SMOOTH); wait(3, "lowered in bin")
d.ctrl[GA] = 0; wait(1.5, "released")
arm(Q["home"]); wait(4, "home")
ok = np.linalg.norm(d.xpos[b][:2] - [0.27, 0.45]) < 0.11
print("WORKFLOW RESULT:", "IN METAL BIN" if ok else "NOT IN BIN")

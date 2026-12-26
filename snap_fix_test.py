"""Offline: how many in-between waypoints keep the bracket in the gripper? (also tests housing nudge)"""
import json, sys, numpy as np, mujoco
UR7="7d7ab587d8cd46f7ba8d82c31146d60f__"; GRIP="6665dad24128415c857bd76c0c32a56a__"
m=mujoco.MjModel.from_xml_path(sys.argv[1])
P=json.load(open("ur7_poses.json")); J=P["joints"]; Q=P["poses_rad"]
A=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_ACTUATOR,UR7+j+"_position") for j in J]
GA=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_ACTUATOR,GRIP+"finger_motor")
b=m.body("procedural__part_bracket__0").id; h=m.body("procedural__part_housing__0").id
def run(n_lift, n_swing, n_drop, step_s, housing_shift=(0,0)):
    m.body_pos[h][:2]=np.array([0.6,0.17])+housing_shift
    d=mujoco.MjData(m)
    for a,j,v in zip(A,J,Q["home"]): d.qpos[m.joint(UR7+j).qposadr[0]]=v; d.ctrl[a]=v
    mujoco.mj_forward(m,d)
    pen=min([d.contact[i].dist for i in range(d.ncon)]+[0])
    cur=np.array(Q["home"])
    def wait(s):
        for _ in range(int(s/m.opt.timestep)): mujoco.mj_step(m,d)
    def go(q,n,settle):
        nonlocal cur
        q=np.array(q)
        for k in range(1,n+1):
            for a,v in zip(A,cur+(q-cur)*k/n): d.ctrl[a]=v
            wait(step_s if n>1 else 0)
        wait(settle); cur=q
    wait(1); go(Q["look"],1,3); go(Q["pre_grasp"],1,4); go(Q["grasp"],1,3)
    d.ctrl[GA]=0.8; wait(2)
    go(Q["lift"],n_lift,1); held=d.xpos[b][2]>0.8
    go(Q["above_bin"],n_swing,1); go(Q["drop"],n_drop,1)
    d.ctrl[GA]=0; wait(1.5); go(Q["home"],4,2)
    ok=np.linalg.norm(d.xpos[b][:2]-[0.27,0.45])<0.11
    return pen, held, ok, d.xpos[b].copy()
for n,s in [(1,0),(4,0.25),(8,0.25),(12,0.25),(8,0.5)]:
    pen,held,ok,pos=run(n,n,n,s)
    print(f"waypoints={n:2d} every {s:.2f}s: held after lift={held}, IN BIN={ok}, final {np.round(pos,3)}")
pen,held,ok,pos=run(8,8,8,0.25,(0.015,0.015))
print(f"housing moved +1.5 cm x/y: deepest start overlap {pen*1000:.1f} mm, IN BIN={ok}")

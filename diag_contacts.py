"""Log the first contacts on the bracket during approach and closing (offline)."""
import json, sys, numpy as np, mujoco
UR7="7d7ab587d8cd46f7ba8d82c31146d60f__"; G="6665dad24128415c857bd76c0c32a56a__"
P=json.load(open("ur7_poses.json")); J=P["joints"]; Q=P["poses_rad"]
m=mujoco.MjModel.from_xml_path(sys.argv[1]); d=mujoco.MjData(m)
A=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_ACTUATOR,UR7+j+"_position") for j in J]
GA=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_ACTUATOR,G+"finger_motor")
b=m.body("procedural__part_bracket__0").id
qa=m.joint(G+"robotiq_85_left_knuckle_joint").qposadr[0]
for a,j,v in zip(A,J,Q["home"]): d.qpos[m.joint(UR7+j).qposadr[0]]=v; d.ctrl[a]=v
mujoco.mj_forward(m,d); seen=set()
def log(phase):
    for i in range(d.ncon):
        c=d.contact[i]; b1,b2=m.geom_bodyid[c.geom1],m.geom_bodyid[c.geom2]
        if b in (b1,b2):
            o=m.body(b2 if b1==b else b1).name.replace(G,"grip:").replace(UR7,"ur7:")
            if o not in seen:
                seen.add(o); print(f"{phase:8s} t={d.time:5.2f}s bracket touches {o:40s} bracket={np.round(d.xpos[b],3)} knuckle={d.qpos[qa]:.2f}")
def go(q,sec,phase):
    s0=np.array([d.ctrl[a] for a in A]); q=np.array(q); n=int(sec/m.opt.timestep)
    for k in range(n):
        s=min(1,(k+1)/(0.7*n))
        for a,v in zip(A,s0+(q-s0)*s): d.ctrl[a]=v
        mujoco.mj_step(m,d); log(phase)
go(Q["pre_grasp"],3,"approach"); go(Q["grasp"],3,"descend")
print("before close: bracket", np.round(d.xpos[b],3))
d.ctrl[GA]=0.8
for k in range(750):
    mujoco.mj_step(m,d); log("close")
    if k%75==0: print(f"   close t+{k*0.002:.2f}s knuckle={d.qpos[qa]:.2f} bracket={np.round(d.xpos[b],3)}")
print("compiler autolimits / joint limited flags:")
for n in ["left_knuckle","right_knuckle","left_inner_knuckle","right_inner_knuckle","left_finger_tip","right_finger_tip"]:
    j=m.joint(G+f"robotiq_85_{n}_joint")
    print(f"  {n:20s} limited={m.jnt_limited[j.id]} range={np.round(m.jnt_range[j.id],2)} q={d.qpos[j.qposadr[0]]:+.3f}")
print("equality solref/solimp (first):", m.eq_solref[0], m.eq_solimp[0], "n eq:", m.neq)

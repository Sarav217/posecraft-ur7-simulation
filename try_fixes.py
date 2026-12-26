"""Try gripper fixes on the exported model in memory, then run the full pick cycle (offline)."""
import json, sys, numpy as np, mujoco
UR7="7d7ab587d8cd46f7ba8d82c31146d60f__"; G="6665dad24128415c857bd76c0c32a56a__"
P=json.load(open("ur7_poses.json")); J=P["joints"]; Q=P["poses_rad"]
def trial(force, eq_tc, close, damp):
    m=mujoco.MjModel.from_xml_path(sys.argv[1]); d=mujoco.MjData(m)
    GA=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_ACTUATOR,G+"finger_motor")
    m.actuator_forcerange[GA]=[-force,force]
    if eq_tc: m.eq_solref[:,0]=eq_tc
    if damp:
        for j in range(m.njnt):
            if m.joint(j).name.startswith(G): m.dof_damping[m.jnt_dofadr[j]]=damp
    A=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_ACTUATOR,UR7+j+"_position") for j in J]
    b=m.body("procedural__part_bracket__0").id
    for a,j,v in zip(A,J,Q["home"]): d.qpos[m.joint(UR7+j).qposadr[0]]=v; d.ctrl[a]=v
    mujoco.mj_forward(m,d)
    def go(q,sec):
        s0=np.array([d.ctrl[a] for a in A]); q=np.array(q); n=int(sec/m.opt.timestep)
        for k in range(n):
            s=min(1,(k+1)/(0.7*n))
            for a,v in zip(A,s0+(q-s0)*s): d.ctrl[a]=v
            mujoco.mj_step(m,d)
    go(Q["pre_grasp"],3); go(Q["grasp"],3)
    d.ctrl[GA]=close
    for _ in range(1000): mujoco.mj_step(m,d)
    slid=np.linalg.norm(d.xpos[b][:2]-[0.55,0.12])
    go(Q["lift"],3); lift=d.xpos[b][2]-0.7625
    go(Q["above_bin"],4); go(Q["drop"],3); carried=d.xpos[b].copy()
    d.ctrl[GA]=0
    for _ in range(750): mujoco.mj_step(m,d)
    go(Q["home"],3)
    ok=np.linalg.norm(d.xpos[b][:2]-[0.27,0.45])<0.12
    print(f"force={force:4.1f} eq_timeconst={eq_tc} damping={damp} close={close}: slid {slid*100:4.1f} cm, lifted {lift*100:5.1f} cm, at drop {np.round(carried,3)}, IN BIN={ok}")
for force in [20,5,2]:
    for eq in [None,0.004]:
        trial(force,eq,0.8,None)
trial(5,0.004,0.8,0.5)
trial(2,0.004,0.8,0.5)

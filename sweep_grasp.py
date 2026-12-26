"""Offline sweep: grasp height x gripper close target, in the exported MuJoCo scene."""
import json, sys, math, numpy as np, mujoco
import ur7_poses as U
UR7="7d7ab587d8cd46f7ba8d82c31146d60f__"; G="6665dad24128415c857bd76c0c32a56a__"
P=json.load(open("ur7_poses.json")); J=P["joints"]; Q=P["poses_rad"]
arm=U.UR7(U.UR7_URDF_FILE); yaw=U.BRACKET_YAW+math.pi/2
m=mujoco.MjModel.from_xml_path(sys.argv[1])
A=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_ACTUATOR,UR7+j+"_position") for j in J]
GA=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_ACTUATOR,G+"finger_motor")
b=m.body("procedural__part_bracket__0").id; t0=m.body(UR7+"tool0").id
def ik(z): return arm.ik(U.tool_down(U.BRACKET_XY, z+U.TCP_OFFSET, yaw), [Q["grasp"]]+U.SEEDS)
def run(dz, close):
    d=mujoco.MjData(m)
    for a,j,v in zip(A,J,Q["home"]): d.qpos[m.joint(UR7+j).qposadr[0]]=v; d.ctrl[a]=v
    mujoco.mj_forward(m,d)
    def go(q,sec):
        s0=np.array([d.ctrl[a] for a in A]); q=np.array(q); n=int(sec/m.opt.timestep)
        for k in range(n):
            s=min(1,(k+1)/(0.7*n)); 
            for a,v in zip(A,s0+(q-s0)*s): d.ctrl[a]=v
            mujoco.mj_step(m,d)
    grasp=ik(U.GRASP_TCP_Z+dz)
    pre=ik(U.GRASP_TCP_Z+0.12)
    go(pre,3); go(grasp,3); zt=d.xpos[t0][2]
    d.ctrl[GA]=close
    for _ in range(750): mujoco.mj_step(m,d)
    xy0=d.xpos[b][:2].copy()
    go(Q["lift"],3)
    lifted=d.xpos[b][2]-0.7625
    go(Q["above_bin"],4); go(Q["drop"],3)
    d.ctrl[GA]=0
    for _ in range(750): mujoco.mj_step(m,d)
    go(Q["home"],3)
    inbin=np.linalg.norm(d.xpos[b][:2]-np.array([0.27,0.45]))<0.12
    return zt, np.linalg.norm(xy0-np.array(U.BRACKET_XY)), lifted, inbin, d.xpos[b].copy()
for dz in [0.0,-0.01,-0.015,-0.02]:
    for close in [0.6,0.8]:
        zt,shift,lift,ok,pos=run(dz,close)
        print(f"grasp dz={dz:+.3f} close={close}: tool0 z={zt:.3f} part slid {shift*100:.1f} cm on close, lifted {lift*100:.1f} cm, in bin={ok}, final {np.round(pos,3)}")

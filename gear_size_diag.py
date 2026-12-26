"""gear_size_diag.py - which gear-blank size can the 2F-85 lift? (offline, free)
Perfect pose, real grasp planner, 6-step lift. Run: python gear_size_diag.py <scene.xml>"""
import math, sys, numpy as np, mujoco
from pick_any import plan_pick, CHOICES
import pick_any
from ur7_poses import UR7, UR7_URDF_FILE
UR7P="7d7ab587d8cd46f7ba8d82c31146d60f__"; GRIP="6665dad24128415c857bd76c0c32a56a__"
J=["shoulder_pan_joint","shoulder_lift_joint","elbow_joint","wrist_1_joint","wrist_2_joint","wrist_3_joint"]
arm=UR7(UR7_URDF_FILE)
class P: pass
for dia in (0.060, 0.050, 0.045):
  for h in (0.045, 0.055):
    m=mujoco.MjModel.from_xml_path(sys.argv[1]); m.opt.noslip_iterations=10
    b=m.body("procedural__part_gear__0").id
    for g in range(m.ngeom):
        if m.geom_bodyid[g]==b: m.geom_size[g][0]=dia/2; m.geom_size[g][1]=h/2
    mujoco.mj_setConst(m, mujoco.MjData(m))
    p=P(); p.centre=np.array([0.40,0.12,0.75+h/2]); p.dims=(dia,dia,h); p.top_z=0.75+h; p.tilt=0; p.yaw=0; p.label="gear_blank"; p.confidence=1
    plan,why=plan_pick(arm,p,"gear")
    d=mujoco.MjData(m); a=m.joint("procedural__part_gear__0_free").qposadr[0]
    d.qpos[a:a+3]=[0.40,0.12,0.75+h/2]
    A=[m.actuator(UR7P+j+"_position").id for j in J]; GA=m.actuator(GRIP+"finger_motor").id
    for ai,j,v in zip(A,J,plan["pre_grasp"]): d.qpos[m.joint(UR7P+j).qposadr[0]]=v; d.ctrl[ai]=v
    def wait(s):
        for _ in range(int(s/m.opt.timestep)): mujoco.mj_step(m,d)
    wait(1)
    for ai,v in zip(A,plan["grasp"]): d.ctrl[ai]=v
    wait(3); d.ctrl[GA]=0.8; wait(2)
    kn=d.qpos[m.joint(GRIP+"robotiq_85_left_knuckle_joint").qposadr[0]]
    cz=sorted(round(float(c.pos[2]),3) for c in d.contact[:d.ncon] if b in (m.geom_bodyid[c.geom1],m.geom_bodyid[c.geom2]))
    z0=d.xpos[b][2]; cur=np.array(plan["grasp"])
    for i in range(1,7):
        for ai,v in zip(A,cur+(np.array(plan["lift"])-cur)*i/6): d.ctrl[ai]=v
        wait(0.25)
    wait(2)
    print(f"gear dia {dia*1000:.0f} x {h*1000:.0f} mm: knuckle {kn:.3f}  contact z {cz[:3]}..{cz[-2:]}  lift {(d.xpos[b][2]-z0)*100:5.1f} cm")

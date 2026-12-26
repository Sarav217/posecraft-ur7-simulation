"""short_grasp_diag.py - why do the gear (22 mm) and shaft (18 mm) not lift?
Tries grasp heights and contact friction, reports finger contacts and the lift.
Run: python short_grasp_diag.py <scene.xml>"""
import json, math, sys, numpy as np, mujoco
from pick_any import plan_pick, find_part, classify_resting, HOME, PARK, CHOICES
from ur7_poses import UR7, UR7_URDF_FILE, GRASP_TCP_Z
import pick_any
UR7P="7d7ab587d8cd46f7ba8d82c31146d60f__"; GRIP="6665dad24128415c857bd76c0c32a56a__"
J=["shoulder_pan_joint","shoulder_lift_joint","elbow_joint","wrist_1_joint","wrist_2_joint","wrist_3_joint"]
LAYOUT={"gear":(0.40,0.12,0.0),"shaft":(0.66,0.03,-63.0)}
TRUE={"gear":((0.060,0.060,0.022)),"shaft":((0.100,0.018,0.018))}
base=mujoco.MjModel.from_xml_path(sys.argv[1]); arm=UR7(UR7_URDF_FILE)
class P:  # a perfect detection, to isolate grasping from perception
    def __init__(s,k):
        x,y,yaw=LAYOUT[k]; s.centre=np.array([x,y,0.75+TRUE[k][2]/2]); s.dims=TRUE[k]; s.top_z=0.75+TRUE[k][2]
        s.tilt=0.0; s.yaw=math.radians(yaw); s.label=CHOICES[k]["label"]; s.confidence=1
for k in LAYOUT:
  for dz in (0.0,-0.006,-0.012):
    for fr in (0.4,1.0):
      m=base; m.opt.noslip_iterations=10
      b=m.body(f"procedural__part_{k}__0").id
      for g in range(m.ngeom):
          if m.geom_bodyid[g]==b and m.geom_contype[g]: m.geom_friction[g][0]=fr
      pick_any.GRASP_TCP_Z=GRASP_TCP_Z+dz
      plan,why=plan_pick(arm,P(k),k)
      if plan is None: print(k,dz,fr,"no plan",why); continue
      d=mujoco.MjData(m); a=m.joint(f"procedural__part_{k}__0_free").qposadr[0]
      x,y,yaw=LAYOUT[k]; d.qpos[a:a+2]=[x,y]; d.qpos[a+3:a+7]=[math.cos(math.radians(yaw)/2),0,0,math.sin(math.radians(yaw)/2)]
      A=[m.actuator(UR7P+j+"_position").id for j in J]; GA=m.actuator(GRIP+"finger_motor").id
      for ai,j,v in zip(A,J,plan["pre_grasp"]): d.qpos[m.joint(UR7P+j).qposadr[0]]=v; d.ctrl[ai]=v
      def wait(s):
          for _ in range(int(s/m.opt.timestep)): mujoco.mj_step(m,d)
      wait(1)
      for ai,v in zip(A,plan["grasp"]): d.ctrl[ai]=v
      wait(3); d.ctrl[GA]=0.8; wait(2)
      con=[(m.body(m.geom_bodyid[c.geom1 if m.geom_bodyid[c.geom2]==b else c.geom2]).name.split("__")[-2] if "__" in m.body(m.geom_bodyid[c.geom1 if m.geom_bodyid[c.geom2]==b else c.geom2]).name else "?", round(float(c.pos[2]),4)) for c in d.contact[:d.ncon] if b in (m.geom_bodyid[c.geom1],m.geom_bodyid[c.geom2])]
      knuck=d.qpos[m.joint(GRIP+"robotiq_85_left_knuckle_joint").qposadr[0]]
      z0=d.xpos[b][2]
      cur=np.array(plan["grasp"]); 
      for i in range(1,7):
          for ai,v in zip(A,cur+(np.array(plan["lift"])-cur)*i/6): d.ctrl[ai]=v
          wait(0.25)
      wait(2)
      print(f"{k:5s} tcp {pick_any.GRASP_TCP_Z+0.015:.3f} fric {fr}: knuckle {knuck:.3f} contacts {sorted(set(con))[:6]} lift {(d.xpos[b][2]-z0)*100:5.1f} cm")

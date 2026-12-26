"""Where are the finger pads at the grasp pose, relative to the bracket? (offline)"""
import json, sys, numpy as np, mujoco
UR7="7d7ab587d8cd46f7ba8d82c31146d60f__"; G="6665dad24128415c857bd76c0c32a56a__"
P=json.load(open("ur7_poses.json")); J=P["joints"]
m=mujoco.MjModel.from_xml_path(sys.argv[1]); d=mujoco.MjData(m)
for j,v in zip(J,P["poses_rad"]["grasp"]): d.qpos[m.joint(UR7+j).qposadr[0]]=v
mujoco.mj_forward(m,d)
b=m.body("procedural__part_bracket__0").id
Rb=d.xmat[b].reshape(3,3)
def local(p): return np.round(Rb.T@(p-d.xpos[b]),3)
for n in ["tool0"]: print(n, np.round(d.xpos[m.body(UR7+n).id],3))
base=m.body(G+"robotiq_85_base_link").id
print("gripper base", np.round(d.xpos[base],3), "base z-axis", np.round(d.xmat[base].reshape(3,3)[:,2],3), "x-axis", np.round(d.xmat[base].reshape(3,3)[:,0],3))
for s in ["left","right"]:
    tip=m.body(G+f"robotiq_85_{s}_finger_tip_link").id
    # world AABB of the tip collision geoms
    gs=[g for g in range(m.ngeom) if m.geom_bodyid[g]==tip and m.geom_contype[g]]
    print(s,"tip body", np.round(d.xpos[tip],3), "in bracket frame", local(d.xpos[tip]), "geom centers", [local(d.geom_xpos[g]) for g in gs])
print("bracket half-size (x long, y short, z) = 0.045 0.0175 0.0125")

# Lowest point of each fingertip mesh, for several knuckle angles
qa=m.joint(G+"robotiq_85_left_knuckle_joint").qposadr[0]
mimic={"right_knuckle":-1,"left_inner_knuckle":1,"right_inner_knuckle":-1,"left_finger_tip":-1,"right_finger_tip":1}
for k in [0.0,0.3,0.5,0.6,0.7,0.8]:
    d.qpos[qa]=k
    for n,mu in mimic.items(): d.qpos[m.joint(G+f"robotiq_85_{n}_joint").qposadr[0]]=mu*k
    mujoco.mj_forward(m,d)
    out=[]
    for s in ["left","right"]:
        tip=m.body(G+f"robotiq_85_{s}_finger_tip_link").id
        for g in range(m.ngeom):
            if m.geom_bodyid[g]==tip and m.geom_contype[g] and m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH:
                mid=m.geom_dataid[g]; a,n_=m.mesh_vertadr[mid],m.mesh_vertnum[mid]
                V=m.mesh_vert[a:a+n_]@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
                L=(V-d.xpos[b])@Rb
                out.append(f"{s}: lowest z={V[:,2].min():.3f}  inner face y={L[:,1].min() if s=='left' else L[:,1].max():+.3f}")
    print(f"knuckle {k}: "+" | ".join(out))

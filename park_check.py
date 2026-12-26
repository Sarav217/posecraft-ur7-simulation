"""
park_check.py - free offline check of a "park" pose for the UR7.

Park = arm turned away from the table so the overhead camera sees the whole
pick table and the bins. For each candidate: render the overhead camera, count
how many pixels show any part of the UR7 or its gripper/camera, then drive
home -> park in physics and report any contact with the table, bins or parts.

Run:  python park_check.py <mujoco_scene.xml>
"""
import json, math, sys
import numpy as np, mujoco, cv2

UR7P = "7d7ab587d8cd46f7ba8d82c31146d60f__"
ROBOT = ("7d7ab587d8cd46f7ba8d82c31146d60f__", "6665dad24128415c857bd76c0c32a56a__",
         "a0de1d27924b46cb895cddc4a763a331__")
OVERHEAD = "60d367a383bc4206a6f430e2d83cafef__color_camera"
m = mujoco.MjModel.from_xml_path(sys.argv[1])
P = json.load(open("ur7_poses.json")); J = P["joints"]; HOME = P["poses_rad"]["home"]
A = [m.actuator(UR7P + j + "_position").id for j in J]
robot_body = np.array([any(m.body(i).name.startswith(p) for p in ROBOT) for i in range(m.nbody)])
r = mujoco.Renderer(m, 400, 640)

CANDIDATES = {
    # pan turned 180 deg from home (arm faces away from the table), upright
    "away_upright": [HOME[0] + math.pi, -1.57, 1.57, -1.57, -1.57, 0.0],
    # same, folded: upper arm leans back, forearm folded down
    "away_folded":  [HOME[0] + math.pi, -2.2, 2.4, -1.77, -1.57, 0.0],
}


def robot_pixels(d):
    """Pixels of the overhead image covered by the robot (segmentation render)."""
    r.enable_segmentation_rendering()
    r.update_scene(d, camera=OVERHEAD); seg = r.render()
    r.disable_segmentation_rendering()
    ids, types = seg[..., 0], seg[..., 1]
    geom = (types == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0)
    hit = np.zeros(ids.shape, bool)
    hit[geom] = robot_body[m.geom_bodyid[ids[geom]]]
    return int(hit.sum())


for name, q in CANDIDATES.items():
    d = mujoco.MjData(m)
    for a, j, v in zip(A, J, HOME):
        d.qpos[m.joint(UR7P + j).qposadr[0]] = v; d.ctrl[a] = v
    mujoco.mj_forward(m, d)
    if name == list(CANDIDATES)[0]:
        print(f"home: robot covers {robot_pixels(d)} overhead pixels")
    # drive home -> park in one jump, as the workflow does (arm is empty)
    bad = set()
    for a, v in zip(A, q): d.ctrl[a] = v
    for _ in range(int(4 / m.opt.timestep)):
        mujoco.mj_step(m, d)
        for i in range(d.ncon):
            b1, b2 = m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2]
            if robot_body[b1] != robot_body[b2]:          # robot touching something else
                other = b2 if robot_body[b1] else b1
                bad.add(m.body(other).name)
    err = max(abs(d.qpos[m.joint(UR7P + j).qposadr[0]] - v) for j, v in zip(J, q))
    px = robot_pixels(d)
    r.update_scene(d, camera=OVERHEAD)
    cv2.imwrite(f"park_{name}.png", cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR))
    print(f"{name}: q={np.round(q, 4).tolist()} reached within {math.degrees(err):.1f} deg, "
          f"robot covers {px} overhead pixels, contacts: {sorted(bad) or 'none'}")

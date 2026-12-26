"""
pose_check_offline.py - free test of the 6D pose step on the exported MuJoCo scene.

For each trial: put the bracket at a random spot and heading, park the UR7 at
the look pose, render the wrist camera, estimate the pose from the image,
re-solve the grasp from that estimate, and run the whole pick in physics.

Run:  python pose_check_offline.py <mujoco_scene.xml> [trials]
"""
import json, math, sys
import numpy as np, mujoco, cv2

from ur7_poses import UR7, UR7_URDF_FILE, camera_pose, TABLE_TOP_Z
from pose_ur7 import estimate_bracket_pose, BRACKET_DIMS
from grasp_ur7 import plan_from_pose

UR7P = "7d7ab587d8cd46f7ba8d82c31146d60f__"
GRIP = "6665dad24128415c857bd76c0c32a56a__"
CAM = "a0de1d27924b46cb895cddc4a763a331__color_camera"
m = mujoco.MjModel.from_xml_path(sys.argv[1])
trials = int(sys.argv[2]) if len(sys.argv) > 2 else 6
P = json.load(open("ur7_poses.json")); J = P["joints"]; Q = P["poses_rad"]
A = [m.actuator(UR7P + j + "_position").id for j in J]
GA = m.actuator(GRIP + "finger_motor").id
bj = m.joint("procedural__part_bracket__0_free").qposadr[0]
b = m.body("procedural__part_bracket__0").id
arm = UR7(UR7_URDF_FILE)
renderer = mujoco.Renderer(m, 480, 640)
rng = np.random.default_rng(7)


def run_pick(d, plan):
    """Same motion as the workflow: snap moves when empty, 6 small steps when loaded."""
    cur = np.array(Q["look"])
    def wait(s):
        for _ in range(int(s / m.opt.timestep)): mujoco.mj_step(m, d)
    def go(q, steps=1, settle=2.0):
        nonlocal cur
        q = np.array(q)
        for k in range(1, steps + 1):
            for a, v in zip(A, cur + (q - cur) * k / steps): d.ctrl[a] = v
            if k < steps: wait(0.25)
        wait(settle); cur = q
    go(plan["pre_grasp"], 1, 3); go(plan["grasp"], 1, 3)
    d.ctrl[GA] = 0.8; wait(2)
    go(plan["lift"], 6, 3); lifted = d.xpos[b][2] > 0.80
    go(Q["above_bin"], 6, 3); go(Q["drop"], 6, 3)
    d.ctrl[GA] = 0.0; wait(1.5)
    return lifted, np.linalg.norm(d.xpos[b][:2] - [0.27, 0.45]) < 0.11


results = []
for t in range(trials):
    # random pose inside the area the look-pose camera sees (first trial = scene pose)
    xy = np.array([0.55, 0.12]) if t == 0 else np.array([0.55, 0.12]) + rng.uniform(-0.04, 0.04, 2)
    yaw = math.radians(37.25) if t == 0 else rng.uniform(-math.pi / 2, math.pi / 2)
    d = mujoco.MjData(m)
    d.qpos[bj:bj + 3] = [xy[0], xy[1], TABLE_TOP_Z + BRACKET_DIMS[2] / 2]   # resting on the table
    d.qpos[bj + 3:bj + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    for a, j, v in zip(A, J, Q["look"]):
        d.qpos[m.joint(UR7P + j).qposadr[0]] = v; d.ctrl[a] = v
    mujoco.mj_forward(m, d)
    if any(d.contact[i].dist < -0.001 and b in (m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2])
           for i in range(d.ncon)):
        print(f"trial {t}: true ({xy[0]:.3f},{xy[1]:.3f}) yaw {math.degrees(yaw):+6.1f}  -> skipped: "
              "bracket would be inside another part")
        continue
    renderer.update_scene(d, camera=CAM)
    bgr = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)       # the SDK gives BGR too
    est = estimate_bracket_pose(bgr, camera_pose(arm, Q["look"]))
    if est is None:
        print(f"trial {t}: true ({xy[0]:.3f},{xy[1]:.3f}) yaw {math.degrees(yaw):+6.1f}  -> NOT DETECTED")
        cv2.imwrite(f"pose_miss_{t}.png", bgr)
        results.append((None, None, False)); continue
    dpos = np.linalg.norm(est["centre"][:2] - xy) * 1000
    dyaw = abs((est["yaw"] - yaw + math.pi / 2) % math.pi - math.pi / 2)
    plan = plan_from_pose(arm, est["centre"][:2], est["yaw"], seed=Q["look"])
    ok = lifted = False
    if plan is not None:
        lifted, ok = run_pick(d, plan)
    print(f"trial {t}: true ({xy[0]:.3f},{xy[1]:.3f}) yaw {math.degrees(yaw):+6.1f} | est "
          f"({est['centre'][0]:.3f},{est['centre'][1]:.3f}) yaw {math.degrees(est['yaw']):+6.1f} | "
          f"err {dpos:4.1f} mm {math.degrees(dyaw):4.1f} deg | plan={'ok' if plan else 'NO IK'} "
          f"lifted={lifted} in_bin={ok}")
    results.append((dpos, math.degrees(dyaw), ok))

found = [r for r in results if r[0] is not None]
print(f"\nDetected {len(found)}/{len(results)}; median error "
      f"{np.median([r[0] for r in found]):.1f} mm, {np.median([r[1] for r in found]):.1f} deg; "
      f"picked into bin {sum(r[2] for r in results)}/{len(results)} valid placements")

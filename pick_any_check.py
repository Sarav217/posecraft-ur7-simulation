"""
pick_any_check.py - free offline test of "choose a part -> 6D pose -> pick it".

For every part the user can choose:
  1. load the exported scene with the NEW layout (all parts and bins inside
     the UR7's reach), arm parked out of the overhead camera's view
  2. render the overhead depth camera, detect all parts + 6D poses
  3. find the chosen part, plan the grasp from its measured pose
  4. run the whole pick in physics, with the workflow's timing and the
     6 small steps on loaded moves
  5. report: detected pose error, lifted?, landed in the right bin?,
     did any other part get knocked?

Run:  python pick_any_check.py <mujoco_scene.xml> [noslip_iterations]
Writes pick_plans.json (joint targets per part) for the workflow builder.
"""
import json, math, sys
import numpy as np, mujoco

from pick_any import CHOICES, BINS, plan_pick, find_part, scan, HOME, PARK
from ur7_poses import UR7, UR7_URDF_FILE

UR7P = "7d7ab587d8cd46f7ba8d82c31146d60f__"
GRIP = "6665dad24128415c857bd76c0c32a56a__"
DEPTH_CAM = "60d367a383bc4206a6f430e2d83cafef__depth_camera"
JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
          "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]

# New layout: (x, y, yaw in degrees). Everything sits where the UR7 reaches
# (y >= 0 side of the table), at least 13 cm apart so open fingers never touch
# a neighbour.
LAYOUT = {
    "bracket": (0.55, 0.12, 37.25),
    "gear":    (0.40, 0.12, 0.0),
    "shaft":   (0.66, 0.03, 0.0),
    "housing": (0.74, 0.20, -25.8),
    "unknown": (0.86, 0.10, 0.0),
}
BODY = {"bracket": "part_bracket", "gear": "part_gear", "shaft": "part_shaft",
        "housing": "part_housing", "unknown": "part_unknown"}

# --as-exported: use the scene exactly as Cyberwave exported it (no local edits)
AS_EXPORTED = "--as-exported" in sys.argv
if AS_EXPORTED:
    sys.argv.remove("--as-exported")
m = mujoco.MjModel.from_xml_path(sys.argv[1])
if len(sys.argv) > 2:
    m.opt.noslip_iterations = int(sys.argv[2])
if not AS_EXPORTED:
    m.body_pos[m.body("procedural__bin_housing__0").id][:2] = BINS["housing"]   # bin moved into reach
# Part shapes the gripper pads can reach (same edit as the cloud scene):
HEIGHT = {"bracket": 0.050, "gear": 0.055, "shaft": 0.100, "housing": 0.040, "unknown": 0.080}
for g in range(0 if AS_EXPORTED else m.ngeom):
    name = m.body(m.geom_bodyid[g]).name
    if name == "procedural__part_gear__0":
        m.geom_size[g][:2] = [0.0225, 0.0275]     # cylinder: dia 60x22 -> dia 45x55 mm
    if name == "procedural__part_unknown__0":
        m.geom_size[g][:2] = [0.015, 0.04]        # cylinder: dia 36x60 -> dia 30x80 mm (unlike any known part)
    if name == "procedural__part_shaft__0":
        m.geom_size[g][:] = [0.009, 0.009, 0.05]   # box half-sizes: shaft stands upright
mujoco.mj_setConst(m, mujoco.MjData(m))
A = [m.actuator(UR7P + j + "_position").id for j in JOINTS]
GA = m.actuator(GRIP + "finger_motor").id
bid = {k: m.body(f"procedural__{v}__0").id for k, v in BODY.items()}
jadr = {k: m.joint(f"procedural__{v}__0_free").qposadr[0] for k, v in BODY.items()}
arm = UR7(UR7_URDF_FILE)
W, H = 848, 480                                    # D455 depth resolution
m.vis.global_.offwidth, m.vis.global_.offheight = max(W, 640), max(H, 480)
renderer = mujoco.Renderer(m, H, W)
renderer.enable_depth_rendering()


def fresh():
    """New physics state: new layout, arm parked, gripper open, settled 1 s."""
    d = mujoco.MjData(m)
    for k, (x, y, yaw) in ({} if AS_EXPORTED else LAYOUT).items():
        a = jadr[k]
        z = 0.75 + HEIGHT[k] / 2                   # resting on the table
        d.qpos[a:a + 3] = [x, y, z]
        d.qpos[a + 3:a + 7] = [math.cos(math.radians(yaw) / 2), 0, 0, math.sin(math.radians(yaw) / 2)]
    for a, j, v in zip(A, JOINTS, PARK):
        d.qpos[m.joint(UR7P + j).qposadr[0]] = v
        d.ctrl[a] = v
    d.ctrl[GA] = 0.0
    for _ in range(500):
        mujoco.mj_step(m, d)
    return d


def overhead_depth(d):
    renderer.update_scene(d, camera=DEPTH_CAM)
    return renderer.render().copy()


def run_pick(d, plan, k):
    """Workflow timing: snap moves when empty, 6 steps of 0.25 s when loaded."""
    b = bid[k]
    cur = np.array(PARK, float)
    def wait(s):
        for _ in range(int(s / m.opt.timestep)):
            mujoco.mj_step(m, d)
    def go(q, steps=1, settle=3.0):
        nonlocal cur
        q = np.array(q, float)
        for i in range(1, steps + 1):
            for a, v in zip(A, cur + (q - cur) * i / steps):
                d.ctrl[a] = v
            if i < steps:
                wait(0.25)
        wait(settle)
        cur = q
    go(HOME, 1, 4)
    # Small steps on the way down too: one big jump lets the joints arrive at
    # different times, and the fingertips dip low enough to sweep a part away.
    go(plan["approach"], 4, 2); go(plan["pre_grasp"], 3, 2); go(plan["grasp"], 3, 3)
    d.ctrl[GA] = 0.8; wait(2)
    z0 = d.xpos[b][2]
    go(plan["lift"], 6, 3); lifted = d.xpos[b][2] > z0 + 0.08
    go(plan["above_bin"], 6, 4)
    held = d.xpos[b][2] > 0.85
    go(plan["drop"], 6, 3)
    d.ctrl[GA] = 0.0; wait(1.5)
    go(HOME, 1, 4); go(PARK, 1, 4)
    bxy = BINS[CHOICES[k]["bin"]]
    return lifted, held, float(np.linalg.norm(d.xpos[b][:2] - bxy))


def detect(d):
    """Overhead depth -> parts with 6D pose (same code the real run uses)."""
    cid = m.camera(DEPTH_CAM).id
    return scan(overhead_depth(d), float(m.cam_fovy[cid]), d.cam_xpos[cid].copy())


plans, ok_count = {}, 0
d0 = fresh()
print("Overhead 6D pose scan of the new layout:")
for p in detect(d0):
    print("  ", p.summary())
for k in CHOICES:
    d = fresh()
    start = {o: d.xpos[bid[o]].copy() for o in bid}
    part = find_part(detect(d), k)
    if part is None:
        print(f"{k:8s} NOT DETECTED"); continue
    x, y, yaw = LAYOUT[k]
    err_mm = np.linalg.norm(part.centre[:2] - [x, y]) * 1000
    plan, why = plan_pick(arm, part, k)
    if plan is None:
        print(f"{k:8s} detected ({err_mm:.1f} mm off) but NO PLAN: {why}"); continue
    plans[k] = {"pose": {"x": round(float(part.centre[0]), 4), "y": round(float(part.centre[1]), 4),
                         "z": round(float(part.centre[2]), 4), "yaw_deg": round(math.degrees(part.yaw), 1),
                         "tilt_deg": round(math.degrees(part.tilt), 1),
                         "dims_mm": [round(v * 1000) for v in part.dims]},
                "bin": CHOICES[k]["bin"], "joints": plan}
    lifted, held, miss = run_pick(d, plan, k)
    knocked = [o for o in bid if o != k and np.linalg.norm(d.xpos[bid[o]][:2] - start[o][:2]) > 0.01]
    ok = lifted and held and miss < 0.11 and not knocked
    ok_count += ok
    print(f"{k:8s} pose err {err_mm:4.1f} mm | lifted={lifted} held_over_bin={held} "
          f"{miss*100:4.1f} cm from {CHOICES[k]['bin']} bin centre | knocked={knocked or 'none'} -> "
          f"{'OK' if ok else 'FAIL'}")

json.dump({"joints": JOINTS, "layout": LAYOUT, "bins": BINS, "plans": plans},
          open("pick_plans.json", "w"), indent=1)
print(f"\n{ok_count}/{len(CHOICES)} parts picked into the right bin (noslip={m.opt.noslip_iterations}). "
      "Wrote pick_plans.json")

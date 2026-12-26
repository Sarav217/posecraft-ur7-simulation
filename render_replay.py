"""
render_replay.py - turn a finished Cyberwave run into an MP4, offline and free.

Cyberwave did not keep a replay recording for this run, so we rebuild it:
  * UR7 arm: the joint targets the cloud MuJoCo sim really applied, read from
    the twin's joint_state_update telemetry (saved JSON pages).
  * Gripper: the open / close commands at the times the workflow run log shows.
  * Everything else (bracket, bins, table) is simulated by local MuJoCo on the
    exported scene, so the bracket's motion is a re-simulation, not a recording.

Run:
  python render_replay.py <mujoco_scene.xml> <out.mp4> <telemetry_page.txt> [more pages...]
"""
import sys, json
from datetime import datetime
import numpy as np, mujoco, cv2

SCENE, OUT, PAGES = sys.argv[1], sys.argv[2], sys.argv[3:]
UR7 = "7d7ab587d8cd46f7ba8d82c31146d60f__"
GRIP = "6665dad24128415c857bd76c0c32a56a__"
JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
          "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]

def ts(s):
    """ISO time string -> seconds (float)."""
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()

T0 = ts("2026-12-25T17:35:59.016Z")          # workflow run started
T_END = ts("2026-12-25T17:36:44.000Z")       # a little after "cycle done"

# ---- 1. read the arm telemetry: time -> applied target for each joint
series = {j: [] for j in JOINTS}
for page in PAGES:
    for row in json.load(open(page))["data"]["items"]:
        md = row["metadata"]; j = md.get("joint_name")
        if j in series:
            target = md.get("applied_position_target", md["joint_state"]["position"])
            series[j].append((ts(row["timestamp"]) - T0, target))
for j in JOINTS:
    series[j].sort()
    print(f"{j:20s} {len(series[j]):4d} samples")

def arm_target(t):
    """Interpolated arm target (radians) at run time t."""
    return [np.interp(t, *zip(*series[j])) for j in JOINTS]

# ---- 2. gripper commands and step captions, from the workflow run log
GRIPPER = [(-1.0, 0.0), (ts("2026-12-25T17:36:03.656Z") - T0, 0.0),
           (ts("2026-12-25T17:36:15.485Z") - T0, 0.8),
           (ts("2026-12-25T17:36:32.595Z") - T0, 0.0)]
CAPTIONS = [("17:35:59.469", "1  Home"), ("17:36:03.656", "Gripper open"),
            ("17:36:05.243", "Camera look pose (30 cm above part)"),
            ("17:36:08.327", "2  Pre-grasp"), ("17:36:12.412", "3  Lower fingers around bracket"),
            ("17:36:15.485", "Gripper close - grasp bracket"), ("17:36:17.563", "4  Lift 15 cm"),
            ("17:36:22.221", "5  Swing over metal bin"), ("17:36:27.913", "6  Lower into metal bin"),
            ("17:36:32.595", "Gripper open - release in bin"), ("17:36:34.183", "7  Return home"),
            ("17:36:38.256", "8  Park arm out of camera view"), ("17:36:42.349", "Pick cycle done")]
CAPTIONS = [(ts("2026-12-25T" + c + "Z") - T0, txt) for c, txt in CAPTIONS]

def gripper_cmd(t):
    return [v for (tt, v) in GRIPPER if tt <= t][-1]

def caption(t):
    past = [txt for (tt, txt) in CAPTIONS if tt <= t]
    return past[-1] if past else "Start"

# ---- 3. set up the scene at the first recorded arm pose
m = mujoco.MjModel.from_xml_path(SCENE)
m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 720   # room for HD frames
d = mujoco.MjData(m)
act = [m.actuator(UR7 + j + "_position").id for j in JOINTS]
grip = m.actuator(GRIP + "finger_motor").id
t = -0.5
for a, j, v in zip(act, JOINTS, arm_target(t)):
    d.qpos[m.joint(UR7 + j).qposadr[0]] = v
    d.ctrl[a] = v
mujoco.mj_forward(m, d)

# Two views: a 3/4 view of the cell, and the real overhead camera in a corner.
W, H, FPS = 1280, 720, 30
r = mujoco.Renderer(m, H, W)
r_top = mujoco.Renderer(m, 240, 384)
view = mujoco.MjvCamera()
view.type = mujoco.mjtCamera.mjCAMERA_FREE
view.lookat[:] = [0.40, 0.28, 0.84]
view.distance, view.azimuth, view.elevation = 1.35, 0, -30   # side view: pick spot and bin both visible
top_cam = [m.camera(i).name for i in range(m.ncam) if "60d367a3" in m.camera(i).name]

video = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
bracket = m.body("procedural__part_bracket__0").id
steps_per_frame = max(1, round(1 / FPS / m.opt.timestep))
frames = 0
while t < T_END - T0:
    for _ in range(steps_per_frame):
        for a, v in zip(act, arm_target(t)):
            d.ctrl[a] = v
        d.ctrl[grip] = gripper_cmd(t)
        mujoco.mj_step(m, d)
        t += m.opt.timestep
    r.update_scene(d, camera=view)
    img = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
    if top_cam:                                   # picture-in-picture overhead view
        r_top.update_scene(d, camera=top_cam[0])
        pip = cv2.cvtColor(r_top.render(), cv2.COLOR_RGB2BGR)
        img[16:16 + 240, W - 400:W - 16] = pip
        cv2.rectangle(img, (W - 401, 15), (W - 15, 257), (255, 255, 255), 1)
        cv2.putText(img, "overhead camera", (W - 392, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.rectangle(img, (0, H - 56), (W, H), (20, 20, 20), -1)
    cv2.putText(img, f"POSECRAFT UR7 pick cycle   t = {max(t, 0):5.1f} s   {caption(t)}",
                (20, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    video.write(img)
    frames += 1
video.release()

final = d.xpos[bracket]
in_bin = np.linalg.norm(final[:2] - [0.27, 0.45]) < 0.11
print(f"wrote {OUT}: {frames} frames ({frames / FPS:.1f} s)")
print("bracket final", np.round(final, 3), "IN METAL BIN" if in_bin else "NOT IN BIN")

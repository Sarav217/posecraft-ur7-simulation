"""
make_cinematic.py - a cinematic MP4 of the UR7 picking ALL five parts by 6D pose.

Free and offline: local MuJoCo re-simulates the exported Cyberwave scene with the
same perception (pick_any.scan) and the same joint plans (pick_any.plan_pick) the
cloud workflow runs, with the workflow's timing (small 0.25 s steps).

  python make_cinematic.py <mujoco_scene.xml> <out.mp4>

Look:  soft key/fill/rim lights with shadows, a slow orbiting camera that follows
the gripper and pushes in for each grasp, letterbox bars, a 6D-pose scan card
(overhead depth + detected pose) before every pick, captions and an end card.
Needs ffmpeg on PATH (H.264 output).
"""
import math, subprocess, sys
import numpy as np, mujoco, cv2

from pick_any import CHOICES, BINS, HOME, PARK, find_part, plan_pick, scan
from ur7_poses import UR7, UR7_URDF_FILE

SCENE, OUT = sys.argv[1], sys.argv[2]
W, H, FPS = 1280, 720, 30
SPEED = 1.5                       # playback speed (1.5x real time)
BAR = 56                          # letterbox bar height (px)
ORDER = ["bracket", "gear", "shaft", "housing", "unknown"]
UR7P = "7d7ab587d8cd46f7ba8d82c31146d60f__"
GRIP = "6665dad24128415c857bd76c0c32a56a__"
DEPTH_CAM = "60d367a383bc4206a6f430e2d83cafef__depth_camera"
JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
          "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
BIN_NAME = {"metal": "METAL bin", "housing": "HOUSING bin", "reject": "REJECT bin"}
ACCENT = (60, 170, 255)
# Drop spot inside each bin (dx, dy from its centre, m). Bracket, gear and shaft
# all go to the 22 x 22 cm metal bin; dropping all three on the centre makes the
# tall shaft land on the gear, so each gets its own corner.
SLOT = {"bracket": (0.045, 0.045), "gear": (-0.045, -0.045), "shaft": (0.045, -0.045),
        "housing": (0.0, 0.0), "unknown": (0.0, 0.0)}           # BGR orange accent

# ---------------------------------------------------------------- scene + lights
spec = mujoco.MjSpec.from_file(SCENE)
for pos, dirn, diff, shadow in [((1.6, -1.2, 2.6), (-0.6, 0.6, -0.8), 0.55, True),    # key
                                ((-0.6, 1.4, 2.2), (0.5, -0.6, -0.7), 0.25, False),   # fill
                                ((0.6, 1.8, 1.4), (0.0, -0.8, -0.3), 0.30, False)]:  # rim
    L = spec.worldbody.add_light()
    L.pos, L.dir, L.diffuse = pos, dirn, [diff] * 3
    L.specular, L.castshadow = [0.15] * 3, shadow
m = spec.compile()
m.vis.headlight.ambient[:] = 0.28
m.vis.headlight.diffuse[:] = 0.25
m.vis.headlight.specular[:] = 0.05
m.vis.quality.shadowsize = 4096
m.vis.quality.offsamples = 4
m.vis.global_.offwidth, m.vis.global_.offheight = W, H
m.opt.noslip_iterations = 10      # same setting the offline 5/5 check used
d = mujoco.MjData(m)

A = [m.actuator(UR7P + j + "_position").id for j in JOINTS]
GA = m.actuator(GRIP + "finger_motor").id
TOOL = m.body(GRIP + "robotiq_85_base_link").id
BODY = {k: m.body(f"procedural__part_{k}__0").id for k in ORDER}

r = mujoco.Renderer(m, H, W)
OPT = mujoco.MjvOption()                       # passed to every update_scene()
r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 1
r_depth = mujoco.Renderer(m, 480, 848)
r_depth.enable_depth_rendering()
arm = UR7(UR7_URDF_FILE)

# ---------------------------------------------------------------- video output
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                       "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                       "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
                       "-movflags", "frag_keyframe+empty_moov", OUT], stdin=subprocess.PIPE)
frames = 0
# Expected length: title 4 s + 5 x (2.6 s scan + 37.75 s of picking / SPEED) + end 5 s
TOTAL_FRAMES = int(4 * FPS + 5 * (2.6 * FPS + 37.75 / SPEED * FPS) + 5 * FPS)


def emit(img):
    global frames
    ff.stdin.write(np.ascontiguousarray(img).tobytes())
    frames += 1
    if frames % 60 == 0:                         # progress line every 2 s of video
        print(f"progress {min(99.9, 100 * frames / TOTAL_FRAMES):5.1f}%  ({frames}/{TOTAL_FRAMES} frames)", flush=True)


# ---------------------------------------------------------------- camera rig
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
TABLE = np.array([0.56, 0.24, 0.80])
rig = {"look": TABLE.copy(), "dist": 1.45, "az": 205.0, "el": -24.0, "t": 0.0}


def update_camera(dt, push_in=False):
    """Slow orbit; follow the gripper loosely; push in while it works low."""
    rig["t"] += dt
    tool = d.xpos[TOOL]
    target_look = 0.55 * TABLE + 0.45 * tool
    target_look[2] = 0.80 + 0.35 * max(0.0, tool[2] - 0.80)
    low = tool[2] < 0.98
    target_dist = 0.95 if (push_in or low) else 1.40
    a = 1 - math.exp(-dt * 1.6)                     # critically-damped feel
    rig["look"] += (target_look - rig["look"]) * a
    rig["dist"] += (target_dist - rig["dist"]) * (1 - math.exp(-dt * 0.9))
    rig["az"] = 205.0 + 28.0 * math.sin(rig["t"] * 0.11)
    rig["el"] = -24.0 + 6.0 * math.sin(rig["t"] * 0.07 + 1.0)
    cam.lookat[:], cam.distance = rig["look"], rig["dist"]
    cam.azimuth, cam.elevation = rig["az"], rig["el"]


# ---------------------------------------------------------------- overlays
FONT = cv2.FONT_HERSHEY_DUPLEX


def text(img, s, org, scale=0.7, color=(255, 255, 255), thick=1):
    cv2.putText(img, s, (org[0] + 1, org[1] + 2), FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def grade(img):
    """Gentle filmic look: lift contrast, warm highlights, vignette, letterbox."""
    f = img.astype(np.float32) / 255.0
    f = np.clip((f - 0.5) * 1.08 + 0.5, 0, 1)
    f[..., 2] *= 1.03; f[..., 0] *= 0.98
    f *= VIGNETTE[..., None]
    out = (np.clip(f, 0, 1) * 255).astype(np.uint8)
    out[:BAR] = 0; out[H - BAR:] = 0
    return out


yy, xx = np.mgrid[0:H, 0:W]
VIGNETTE = 1 - 0.35 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) ** 1.4
VIGNETTE = np.clip(VIGNETTE, 0.55, 1).astype(np.float32)

hud = {"part": "", "bin": "", "step": "", "count": 0, "fade": 1.0}


def compose(img):
    img = grade(img)
    text(img, "POSECRAFT", (28, 36), 0.8, ACCENT, 2)
    text(img, "UR7  |  pick any part by 6D pose", (200, 36), 0.6, (220, 220, 220))
    text(img, f"{SPEED:.1f}x", (W - 70, 36), 0.6, (200, 200, 200))
    if hud["part"]:
        text(img, f"PART  {hud['part'].upper()}", (28, H - 20), 0.75, ACCENT, 2)
        text(img, f"->  {hud['bin']}", (270, H - 20), 0.65)
        text(img, hud["step"], (560, H - 20), 0.65, (230, 230, 230))
        text(img, f"{hud['count']}/5 sorted", (W - 170, H - 20), 0.65, (180, 255, 180))
    if hud["fade"] < 1.0:
        img = (img.astype(np.float32) * hud["fade"]).astype(np.uint8)
    return img


def render_frame(dt, push_in=False):
    update_camera(dt, push_in)
    r.update_scene(d, camera=cam, scene_option=OPT)
    emit(compose(cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)))


# ---------------------------------------------------------------- physics clock
FRAME_DT = SPEED / FPS                   # sim seconds per video frame
clock = {"sim": 0.0, "next": 0.0}


def wait(seconds, push_in=False):
    for _ in range(int(round(seconds / m.opt.timestep))):
        mujoco.mj_step(m, d)
        clock["sim"] += m.opt.timestep
        if clock["sim"] >= clock["next"]:
            render_frame(FRAME_DT, push_in)
            if hud["fade"] < 1.0:
                hud["fade"] = min(1.0, hud["fade"] + 0.08)
            clock["next"] += FRAME_DT


cur = np.array(PARK, float)


def go(q, steps=1, settle=3.0, push_in=False):
    """Same as the workflow: `steps` small moves 0.25 s apart, then settle."""
    global cur
    q = np.array(q, float)
    for i in range(1, steps + 1):
        for a, v in zip(A, cur + (q - cur) * i / steps):
            d.ctrl[a] = v
        if i < steps:
            wait(0.25, push_in)
    wait(settle, push_in)
    cur = q


# ---------------------------------------------------------------- 6D pose card
def project(P, cam_pos, R, f):
    c = R.T @ (np.asarray(P) - cam_pos)
    return int(f * c[0] / c[2] + 424), int(f * c[1] / c[2] + 240)


def scan_card(parts, chosen, cw, ch):
    """Overhead depth, zoomed onto the parts, with every detection and the chosen 6D pose.

    The crop is centred on the detected parts so they fill the card, and the
    colour range is set from the table height so the parts stand out.
    """
    r_depth.update_scene(d, camera=DEPTH_CAM)
    depth = r_depth.render()
    cid = m.camera(DEPTH_CAM).id
    cam_pos = d.cam_xpos[cid].copy()
    R = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)
    f = 240 / math.tan(math.radians(m.cam_fovy[cid]) / 2)
    # crop: box around all part centres + margin, with the card's aspect ratio
    pts = np.array([project(p.centre, cam_pos, R, f) for p in parts] or [(424, 240)], float)
    cx, cy = pts.mean(0)
    half_w = max(110, (pts[:, 0].max() - pts[:, 0].min()) / 2 + 70)
    half_h = max(half_w * ch / cw, (pts[:, 1].max() - pts[:, 1].min()) / 2 + 60)
    half_w = half_h * cw / ch
    x1, y1 = int(max(0, cx - half_w)), int(max(0, cy - half_h))
    x2, y2 = int(min(848, cx + half_w)), int(min(480, cy + half_h))
    crop = depth[y1:y2, x1:x2]
    table = float(np.median(crop))                       # most pixels are table top
    z = np.clip((table - crop) / 0.10, 0, 1)             # 0 = table, 1 = 10 cm above it
    vis = cv2.applyColorMap((40 + 215 * z).astype(np.uint8), cv2.COLORMAP_TURBO)
    vis = cv2.resize(vis, (cw, ch), interpolation=cv2.INTER_CUBIC)
    sx_, sy_ = cw / (x2 - x1), ch / (y2 - y1)

    def P(X):                                            # world point -> card pixel
        u, v = project(X, cam_pos, R, f)
        return int((u - x1) * sx_), int((v - y1) * sy_)

    placed = []                                          # label boxes already drawn
    # chosen part last, so its label is placed after (and drawn over) the others
    for p in sorted(parts, key=lambda q: q is chosen):
        hit = chosen is not None and p is chosen
        col = ACCENT if hit else (235, 235, 235)
        c = np.asarray(p.centre)
        ex, ey = p.R[:, 0] * p.dims[0] / 2, p.R[:, 1] * p.dims[1] / 2
        box = np.array([P(c + a * ex + b * ey) for a, b in [(1, 1), (-1, 1), (-1, -1), (1, -1)]])
        cv2.polylines(vis, [box], True, (0, 0, 0), 5 if hit else 3, cv2.LINE_AA)
        cv2.polylines(vis, [box], True, col, 3 if hit else 1, cv2.LINE_AA)
        o = P(c)
        if hit:
            for axis, ac in [(0, (60, 60, 255)), (1, (60, 255, 60)), (2, (255, 140, 40))]:
                cv2.arrowedLine(vis, o, P(c + p.R[:, axis] * 0.05), ac, 3, cv2.LINE_AA, tipLength=0.25)
        label = p.label + (f"  {p.confidence:.2f}" if p.label != "unknown" else "")
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.5, 1)
        for lx, ly in [(o[0] + 14, o[1] - 14), (o[0] + 14, o[1] + 28), (o[0] - tw - 14, o[1] - 14),
                       (o[0] - tw - 14, o[1] + 28), (o[0] - tw // 2, o[1] - 34), (o[0] - tw // 2, o[1] + 46)]:
            rect = (lx - 4, ly - th - 5, lx + tw + 4, ly + 5)
            if all(rect[2] < q[0] or rect[0] > q[2] or rect[3] < q[1] or rect[1] > q[3] for q in placed):
                break
        placed.append(rect)
        cv2.rectangle(vis, (lx - 4, ly - th - 5), (lx + tw + 4, ly + 5), (20, 20, 20), -1)
        cv2.putText(vis, label, (lx, ly), FONT, 0.5, col, 1, cv2.LINE_AA)
    return vis


def panel_text(img, s, org, scale=0.5, color=(255, 255, 255)):
    """Text on a solid dark strip (no drop shadow: it ghosts on bright images)."""
    (tw, th), _ = cv2.getTextSize(s, FONT, scale, 1)
    cv2.rectangle(img, (org[0] - 6, org[1] - th - 6), (org[0] + tw + 6, org[1] + 6), (15, 15, 15), -1)
    cv2.putText(img, s, org, FONT, scale, color, 1, cv2.LINE_AA)


def show_scan(k, parts, part):
    """Hold a scan card on screen: live 3D view with the depth/6D card on top."""
    ch, cw = 384, 620
    card = scan_card(parts, part, cw, ch)
    x0, y0 = W - cw - 28, BAR + 20
    hud["step"] = "6D pose scan (overhead depth camera)"
    for i in range(int(2.6 * FPS)):
        update_camera(1 / FPS)
        r.update_scene(d, camera=cam, scene_option=OPT)
        img = compose(cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR))
        a = min(1.0, i / 8)
        roi = img[y0:y0 + ch, x0:x0 + cw]
        img[y0:y0 + ch, x0:x0 + cw] = cv2.addWeighted(card, a, roi, 1 - a, 0)
        cv2.rectangle(img, (x0 - 1, y0 - 1), (x0 + cw, y0 + ch), ACCENT, 2)
        panel_text(img, "OVERHEAD DEPTH  -  6D POSE", (x0 + 12, y0 + 24), 0.55, ACCENT)
        if part is not None:
            x, y, zc = part.centre
            lines = [f"{part.label}   confidence {part.confidence:.2f}",
                     f"x {x:.3f}  y {y:.3f}  z {zc:.3f} m",
                     f"yaw {math.degrees(part.yaw):+.1f}   tilt {math.degrees(part.tilt):.1f} deg"]
            for j, s in enumerate(lines):
                panel_text(img, s, (x0 + 12, y0 + ch - 62 + 24 * j))
        emit(img)


def title_card(lines, seconds, sub=None):
    for i in range(int(seconds * FPS)):
        update_camera(1 / FPS)
        r.update_scene(d, camera=cam, scene_option=OPT)
        img = grade(cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR))
        fade = min(1.0, i / 15, (seconds * FPS - i) / 15)
        dark = (img.astype(np.float32) * (1 - 0.55 * fade)).astype(np.uint8)
        for j, (s, scale, col) in enumerate(lines):
            (tw, th), _ = cv2.getTextSize(s, FONT, scale, 2)
            colf = tuple(int(c * fade) for c in col)
            cv2.putText(dark, s, ((W - tw) // 2, H // 2 - 40 + j * 56), FONT, scale, colf, 2, cv2.LINE_AA)
        if sub:
            for j, s in enumerate(sub):
                (tw, th), _ = cv2.getTextSize(s, FONT, 0.6, 1)
                cv2.putText(dark, s, ((W - tw) // 2, H // 2 + 90 + j * 30), FONT, 0.6,
                            tuple(int(200 * fade) for _ in range(3)), 1, cv2.LINE_AA)
        emit(dark)


# ---------------------------------------------------------------- the film
for a, j, v in zip(A, JOINTS, PARK):
    d.qpos[m.joint(UR7P + j).qposadr[0]] = v
    d.ctrl[a] = v
for _ in range(500):
    mujoco.mj_step(m, d)

title_card([("POSECRAFT", 2.0, ACCENT), ("Pick any part by 6D pose", 1.0, (255, 255, 255))], 4.0,
           sub=["UR7 + Robotiq 2F-85  |  overhead RGB-D camera  |  MuJoCo physics",
                "choose a part -> estimate its 6D pose -> grasp -> sort into its bin"])

results = []
for k in ORDER:
    start = {o: d.xpos[BODY[o]].copy() for o in ORDER}
    hud.update(part=k, bin=BIN_NAME[CHOICES[k]["bin"]], step="")
    cid = m.camera(DEPTH_CAM).id
    r_depth.update_scene(d, camera=DEPTH_CAM)
    parts = scan(r_depth.render().copy(), float(m.cam_fovy[cid]), d.cam_xpos[cid].copy())
    part = find_part(parts, k)
    show_scan(k, parts, part)
    if part is None:
        results.append((k, False, "not detected")); continue
    plan, why = plan_pick(arm, part, k, slot=SLOT[k])
    if plan is None:
        results.append((k, False, why)); continue
    b = BODY[k]
    hud["step"] = "Home";                     go(HOME, 1, 4)
    hud["step"] = "Approach";                 go(plan["approach"], 4, 2)
    hud["step"] = "Pre-grasp";                go(plan["pre_grasp"], 3, 2, push_in=True)
    hud["step"] = "Lower fingers";            go(plan["grasp"], 3, 3, push_in=True)
    hud["step"] = "Grasp";  d.ctrl[GA] = 0.8; wait(2, push_in=True)
    z0 = d.xpos[b][2]
    hud["step"] = "Lift";                     go(plan["lift"], 6, 3)
    lifted = d.xpos[b][2] > z0 + 0.08
    hud["step"] = "Swing over bin";           go(plan["above_bin"], 6, 4)
    hud["step"] = "Lower into bin";           go(plan["drop"], 6, 3, push_in=True)
    hud["step"] = "Release"; d.ctrl[GA] = 0.0; wait(1.5, push_in=True)
    miss = float(np.linalg.norm(d.xpos[b][:2] - BINS[CHOICES[k]["bin"]]))
    knocked = [o for o in ORDER if o != k and o not in [x[0] for x in results]
               and np.linalg.norm(d.xpos[BODY[o]][:2] - start[o][:2]) > 0.01]
    ok = lifted and miss < 0.11 and not knocked
    hud["count"] += ok
    hud["step"] = ("PLACED  %.1f cm from bin centre" % (miss * 100)) if ok else "MISSED"
    go(HOME, 1, 4)
    hud["step"] = "Park (camera view clear)"; go(PARK, 1, 3)
    results.append((k, ok, f"{miss*100:.1f} cm from centre" + (f", knocked {knocked}" if knocked else "")))
    print(f"{k:8s} {'OK ' if ok else 'FAIL'} {results[-1][2]}", flush=True)

hud.update(part="", step="")
n_ok = sum(ok for _, ok, _ in results)
title_card([(f"{n_ok}/5 parts sorted", 1.6, (180, 255, 180) if n_ok == 5 else (80, 80, 255))], 5.0,
           sub=[f"{k:8s}  ->  {BIN_NAME[CHOICES[k]['bin']]:12s}  {'OK' if ok else 'FAIL'}   {info}"
                for k, ok, info in results])
ff.stdin.close(); ff.wait()
print(f"wrote {OUT}: {frames} frames ({frames / FPS:.1f} s), {n_ok}/5 sorted")

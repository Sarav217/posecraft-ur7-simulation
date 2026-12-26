"""
synth.py - a free, offline stand-in for the Cyberwave cell.

FakeCell has the same methods as robot.Cell (move, follow, open, close,
knuckle, depth), so main.py's controller runs unchanged against it:
  * depth(): a synthetic overhead depth image, rendered with a z-buffer from
    the SAME camera model perception.py inverts (pose, FOV), plus 1 mm noise
  * the arm is the URDF kinematic model; a part is "grasped" only if the
    fingertip point is inside it AND it fits across the fingers
  * physics-lite: grasped parts follow the TCP, released parts drop flat,
    a closed gripper dragged through a part pushes it (used by the nudge)
  * fault injection: some first grasps "slip" so the recovery loop is tested
This is NOT a physics simulation - it checks the software logic for free.
MuJoCo (main.py --mode simulation) is the real test.
"""

import math

import numpy as np

import config
from kinematics import make_T, rot_rpy

H, W = 400, 640


def obj(name, kind, size, xy, yaw=0.0, tilt=0.0, z_base=None):
    """size: box (x, y, z) or cylinder (radius, height)."""
    R = rot_rpy(0, tilt, yaw) if kind == "box" else rot_rpy(tilt, 0, yaw)
    h = size[2] if kind == "box" else size[1]
    half_x = (size[0] if kind == "box" else size[0] * 2) / 2
    z0 = config.TABLE_TOP_Z if z_base is None else z_base
    zc = z0 + h / 2 * math.cos(tilt) + half_x * math.sin(abs(tilt))
    return {"name": name, "kind": kind, "size": np.array(size, float),
            "pos": np.array([xy[0], xy[1], zc]), "R": R}


def scene_cyberwave():
    """The parts exactly as placed in the POSECRAFT Workcell environment."""
    return [
        obj("l_bracket", "box", (0.09, 0.035, 0.025), (0.55, 0.12), 0.65),
        obj("gear_blank", "cyl", (0.03, 0.022), (0.68, -0.08)),
        obj("hex_shaft", "box", (0.10, 0.018, 0.018), (0.50, -0.10), -1.1),
        obj("sensor_housing", "box", (0.05, 0.045, 0.04), (0.60, 0.17), -0.45),
        obj("cover_plate", "box", (0.07, 0.045, 0.008), (0.645, 0.185), -0.45, 0.35),
        obj("unknown", "cyl", (0.018, 0.06), (0.60, -0.22)),
    ]


def scene_random(rng):
    """Random clutter: random poses, one steep leaning part, one stacked overlap."""
    specs = [("l_bracket", "box", (0.09, 0.035, 0.025)), ("gear_blank", "cyl", (0.03, 0.022)),
             ("hex_shaft", "box", (0.10, 0.018, 0.018)), ("sensor_housing", "box", (0.05, 0.045, 0.04)),
             ("cover_plate", "box", (0.07, 0.045, 0.008)), ("unknown", "cyl", (0.018, 0.06))]
    x0, x1, y0, y1 = config.PICK_ZONE
    placed = []
    for name, kind, size in specs:
        for _ in range(200):
            xy = (rng.uniform(x0 + 0.05, x1 - 0.05), rng.uniform(y0 + 0.05, y1 - 0.05))
            if math.hypot(*xy) > config.MAX_REACH - 0.03:
                continue
            if all(math.hypot(xy[0] - o["pos"][0], xy[1] - o["pos"][1]) > 0.11 for o in placed):
                break
        placed.append(obj(name, kind, size, xy, rng.uniform(-math.pi, math.pi)))
    # overlap: shaft lies across the top of the bracket
    b = placed[0]
    top = b["pos"][2] + 0.0125
    placed[2] = obj("hex_shaft", "box", (0.10, 0.018, 0.018), (b["pos"][0] + 0.02, b["pos"][1]),
                    rng.uniform(-math.pi, math.pi), z_base=top)
    # steep lean: cover plate at 55 deg (too steep -> must be nudged first)
    c = placed[4]
    placed[4] = obj("cover_plate", "box", (0.07, 0.045, 0.008), c["pos"][:2], c_yaw := rng.uniform(-3, 3),
                    math.radians(55))
    return placed


def surface_points(o, step=0.0012):
    """Dense points on the visible (top + side) surface of a part."""
    if o["kind"] == "box":
        sx, sy, sz = o["size"] / 2
        pts = []
        for axis, s in ((2, sz), (0, sx), (1, sy)):
            for sign in (1, -1):
                a, b = [i for i in range(3) if i != axis]
                ua = np.arange(-o["size"][a] / 2, o["size"][a] / 2 + 1e-9, step)
                ub = np.arange(-o["size"][b] / 2, o["size"][b] / 2 + 1e-9, step)
                A, B = np.meshgrid(ua, ub)
                P = np.zeros((A.size, 3))
                P[:, a], P[:, b], P[:, axis] = A.ravel(), B.ravel(), sign * s
                pts.append(P)
        local = np.vstack(pts)
    else:
        r, h = o["size"]
        rr, th = np.meshgrid(np.arange(0, r + 1e-9, step), np.linspace(0, 2 * math.pi, int(2 * math.pi * r / step)))
        top = np.column_stack([(rr * np.cos(th)).ravel(), (rr * np.sin(th)).ravel(), np.full(rr.size, h / 2)])
        zz, th2 = np.meshgrid(np.arange(-h / 2, h / 2, step), np.linspace(0, 2 * math.pi, int(2 * math.pi * r / step)))
        side = np.column_stack([(r * np.cos(th2)).ravel(), (r * np.sin(th2)).ravel(), zz.ravel()])
        local = np.vstack([top, side])
    return local @ o["R"].T + o["pos"]


def inside(o, p, margin=0.004):
    local = o["R"].T @ (p - o["pos"])
    if o["kind"] == "box":
        return bool(np.all(np.abs(local) <= o["size"] / 2 + margin))
    r, h = o["size"]
    return math.hypot(local[0], local[1]) <= r + margin and abs(local[2]) <= h / 2 + margin


def extent_along(o, d):
    d = o["R"].T @ d
    if o["kind"] == "box":
        return float(np.sum(np.abs(d) * o["size"]))
    r, h = o["size"]
    return float(2 * r * math.hypot(d[0], d[1]) + h * abs(d[2]))


class FakeCell:
    def __init__(self, arm, seed=1, scene=None, slip_first=True):
        self.arm = arm
        self.rng = np.random.default_rng(seed)
        self.objects = scene_cyberwave() if (scene == "cyberwave" or seed == 0) else scene_random(self.rng)
        self.q = np.array(config.HOME_Q, float)
        self.held, self.offset, self.closed = None, None, False
        self.knuckle_cmd = 0.0
        self.slip = set(o["name"] for o in self.objects
                        if slip_first and o["name"] in ("gear_blank", "sensor_housing"))
        self.moves = 0

    # ---------------------------------------------------------- arm
    def tcp(self):
        return self.arm.fk(self.q)

    def move(self, q, timeout=None):
        T_old = self.tcp()
        self.q = np.array(q, float)
        T = self.tcp()
        self.moves += 1
        if self.held is not None:
            self.held["pos"] = T[:3, :3] @ self.offset[0] + T[:3, 3]
            self.held["R"] = T[:3, :3] @ self.offset[1]
        elif self.closed:                                   # pushing with closed fingers
            delta = T[:3, 3] - T_old[:3, 3]
            for o in self.objects:
                if inside(o, T[:3, 3], margin=0.02) and np.linalg.norm(delta[:2]) > 1e-4:
                    o["pos"][:2] += delta[:2]
                    yaw = math.atan2(o["R"][1, 0], o["R"][0, 0])
                    half = (o["size"][2] if o["kind"] == "box" else o["size"][1]) / 2
                    o["R"] = rot_rpy(0, 0, yaw)                # knocked flat
                    o["pos"][2] = config.TABLE_TOP_Z + half
        return 0.0

    def follow(self, path):
        for q in path:
            self.move(q)
        return 0.0

    # ---------------------------------------------------------- gripper
    def close(self):
        self.closed = True
        T = self.tcp()
        finger_dir = T[:3, 0]
        for o in sorted(self.objects, key=lambda o: -o["pos"][2]):
            if inside(o, T[:3, 3]) and extent_along(o, finger_dir) <= config.GRIPPER_MAX_OPENING:
                if o["name"] in self.slip:                  # injected fault: slips once
                    self.slip.discard(o["name"])
                    o["pos"][:2] += self.rng.uniform(-0.012, 0.012, 2)
                    yaw = math.atan2(o["R"][1, 0], o["R"][0, 0]) + 0.3
                    o["R"] = rot_rpy(0, 0, yaw) @ rot_rpy(*[0, 0, 0]) if o["kind"] == "box" else o["R"]
                    self.knuckle_cmd = 0.8
                    return
                self.held = o
                self.offset = (T[:3, :3].T @ (o["pos"] - T[:3, 3]), T[:3, :3].T @ o["R"])
                self.knuckle_cmd = 0.8 * extent_along(o, finger_dir) / config.GRIPPER_MAX_OPENING
                return
        self.knuckle_cmd = 0.8

    def open(self):
        self.closed = False
        self.knuckle_cmd = 0.0
        if self.held is not None:
            o, self.held = self.held, None
            yaw = math.atan2(o["R"][1, 0], o["R"][0, 0])
            o["R"] = rot_rpy(0, 0, yaw)
            half = (o["size"][2] if o["kind"] == "box" else o["size"][1]) / 2
            under = [p for p in self.objects if p is not o and inside(p, np.array([*o["pos"][:2], p["pos"][2]]), 0.0)]
            floor = config.TABLE_TOP_Z + 0.01 if self.on_bin(o["pos"]) else config.TABLE_TOP_Z
            if under:
                floor = max(floor, max(p["pos"][2] + 0.01 for p in under))
            o["pos"][2] = floor + half

    def knuckle(self):
        return self.knuckle_cmd

    @staticmethod
    def on_bin(p):
        return any(abs(p[0] - bx) < 0.11 and abs(p[1] - by) < 0.11 for bx, by in config.BINS.values())

    # ---------------------------------------------------------- camera
    def depth(self):
        cam_pos = np.array(config.OVERHEAD_CAM_POS)
        cam_R = np.array(config.OVERHEAD_CAM_R, float)
        fy = (H / 2) / math.tan(math.radians(config.DEPTH_VFOV_DEG) / 2)
        cx, cy = (W - 1) / 2, (H - 1) / 2
        # table + bin pads, analytically per pixel
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        rays = np.stack([(u - cx) / fy, (v - cy) / fy, np.ones_like(u, float)], -1) @ cam_R.T
        t = (config.TABLE_TOP_Z - cam_pos[2]) / rays[..., 2]
        hit = cam_pos + rays * t[..., None]
        on_bins = np.zeros((H, W), bool)
        for bx, by in config.BINS.values():
            on_bins |= (np.abs(hit[..., 0] - bx) < 0.11) & (np.abs(hit[..., 1] - by) < 0.11)
        world_z = np.where(on_bins, config.TABLE_TOP_Z + 0.01, config.TABLE_TOP_Z)
        depth = (world_z - cam_pos[2]) / rays[..., 2]       # depth = camera-z distance
        # parts, z-buffered
        for o in self.objects:
            p = (surface_points(o) - cam_pos) @ cam_R       # world -> camera
            p = p[p[:, 2] > 0.05]
            uu = np.round(p[:, 0] / p[:, 2] * fy + cx).astype(int)
            vv = np.round(p[:, 1] / p[:, 2] * fy + cy).astype(int)
            ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            np.minimum.at(depth, (vv[ok], uu[ok]), p[ok, 2])
        return depth + self.rng.normal(0, 0.001, depth.shape)


class MirrorCell:
    """Playground helper: the real twin moves, the ghost FakeCell senses.

    Every command goes to BOTH. Feedback (knuckle, depth) comes from the
    ghost, because playground mode has no cameras or contact physics. The
    real twin's measured joints are still checked inside robot.Cell.move().
    """

    def __init__(self, real, ghost):
        self.real, self.ghost = real, ghost
        self.worst_error = 0.0

    @property
    def q(self):
        return self.real.q

    def move(self, q, timeout=8.0):
        self.ghost.move(q)
        err = self.real.move(q, timeout)
        if err is not None:
            self.worst_error = max(self.worst_error, err)
        return err

    def follow(self, path):
        for q in path:
            self.move(q)
        return self.worst_error

    def open(self):
        self.ghost.open()
        self.real.open()

    def close(self):
        self.ghost.close()
        self.real.close()

    def knuckle(self):
        return self.ghost.knuckle()

    def depth(self):
        return self.ghost.depth()

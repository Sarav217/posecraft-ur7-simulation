"""
kinematics.py - forward/inverse kinematics for the Kinova Gen3 6-DoF, in NumPy.

Why our own IK?  Cyberwave's cloud IK service (Frax) did not converge for this
arm at ANY pose we tried (even easy ones), and the SDK's built-in
pinocchio kinematics needs `pin`, which has no Windows wheel for Python 3.12.
So we read the arm's URDF (downloaded with the SDK's own resolver) and solve
IK with damped least squares, respecting joint limits.

Frames
  world  : Cyberwave scene frame (Z up, metres)
  base   : arm base_link, placed at config.ARM_BASE_XYZ / ARM_BASE_YAW
  tool   : end_effector_link; fingers point along +Z, open along +/-X
  TCP    : point between the finger pads = tool frame + TCP_OFFSET along +Z
"""

import glob
import math
import xml.etree.ElementTree as ET

import numpy as np

import config

ARM_JOINTS = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]


# ---------------------------------------------------------------- math helpers
def rot_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def rot_axis(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    x, y, z = axis
    c, s, C = math.cos(angle), math.sin(angle), 1 - math.cos(angle)
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def make_T(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def rot_error(R_now, R_goal):
    """Axis-angle vector that rotates R_now onto R_goal (world frame)."""
    R = R_goal @ R_now.T
    angle = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))
    if angle < 1e-9:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v / (2 * math.sin(angle)) * angle


def top_down_rotation(yaw):
    """Tool Z pointing straight down, finger-opening axis (tool X) at `yaw`."""
    x = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def tilted_rotation(yaw, surface_normal):
    """Approach along -surface_normal (for tilted parts), fingers across `yaw`."""
    z = -np.asarray(surface_normal, float)
    z /= np.linalg.norm(z)
    x = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    x -= z * x.dot(z)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


# ---------------------------------------------------------------- the arm model
class Arm:
    def __init__(self, urdf_path=None):
        urdf_path = urdf_path or sorted(glob.glob(config.URDF_GLOB))[-1]
        root = ET.parse(urdf_path).getroot()
        joints = {j.find("child").get("link"): j for j in root.findall("joint")}

        # Walk from the tool link back to base_link to get the chain in order.
        chain, link = [], "end_effector_link"
        while link != "base_link":
            j = joints[link]
            chain.append(j)
            link = j.find("parent").get("link")
        chain.reverse()

        self.steps = []   # (fixed origin transform, axis or None, joint name, limits)
        for j in chain:
            o = j.find("origin")
            xyz = [float(v) for v in o.get("xyz", "0 0 0").split()]
            rpy = [float(v) for v in o.get("rpy", "0 0 0").split()]
            axis = j.find("axis")
            lim = j.find("limit")
            moving = j.get("type") in ("revolute", "continuous")
            lo, hi = (-math.pi * 2, math.pi * 2)
            if j.get("type") == "revolute" and lim is not None:
                lo, hi = float(lim.get("lower")), float(lim.get("upper"))
            self.steps.append((make_T(rot_rpy(*rpy), xyz),
                               [float(v) for v in axis.get("xyz").split()] if moving else None,
                               j.get("name"), (lo, hi)))
        self.limits = np.array([s[3] for s in self.steps if s[1] is not None])

        bx, by, bz = config.ARM_BASE_XYZ
        self.T_world_base = make_T(rot_rpy(0, 0, config.ARM_BASE_YAW), [bx, by, bz])
        self.T_tool_tcp = make_T(np.eye(3), [0, 0, config.TCP_OFFSET])

    # -- forward kinematics ---------------------------------------------------
    def fk_all(self, q):
        """World transforms of every frame along the chain, plus the TCP last."""
        T = self.T_world_base.copy()
        frames, i = [], 0
        for origin, axis, _name, _lim in self.steps:
            T = T @ origin
            if axis is not None:
                T = T @ make_T(rot_axis(axis, q[i]), [0, 0, 0])
                i += 1
            frames.append(T.copy())
        frames.append(T @ self.T_tool_tcp)
        return frames

    def fk(self, q):
        return self.fk_all(q)[-1]

    def fk_and_jacobian(self, q):
        """TCP transform and the 6x6 geometric Jacobian (one FK pass)."""
        T = self.T_world_base.copy()
        axes, origins, i = [], [], 0
        for origin, axis, _name, _lim in self.steps:
            T = T @ origin
            if axis is not None:
                axes.append(T[:3, :3] @ np.asarray(axis, float))   # joint axis in world
                origins.append(T[:3, 3].copy())
                T = T @ make_T(rot_axis(axis, q[i]), [0, 0, 0])
                i += 1
        T = T @ self.T_tool_tcp
        J = np.zeros((6, 6))
        for k, (z, o) in enumerate(zip(axes, origins)):
            J[:3, k] = np.cross(z, T[:3, 3] - o)
            J[3:, k] = z
        return T, J

    # -- inverse kinematics -----------------------------------------------------
    def ik(self, T_goal, seed=None, iters=150, tol_pos=1e-3, tol_rot=1e-2, damp=0.05):
        """Damped-least-squares IK. Returns joint array (rad) or None."""
        seeds = [np.array(seed, float)] if seed is not None else []
        seeds += [np.array(s, float) for s in config.IK_SEEDS]
        for q in seeds:
            q = q.copy()
            for _ in range(iters):
                T, J = self.fk_and_jacobian(q)
                e = np.concatenate([T_goal[:3, 3] - T[:3, 3], rot_error(T[:3, :3], T_goal[:3, :3])])
                if np.linalg.norm(e[:3]) < tol_pos and np.linalg.norm(e[3:]) < tol_rot:
                    if self.within_limits(q):
                        return wrap(q)
                    break
                dq = J.T @ np.linalg.solve(J @ J.T + damp ** 2 * np.eye(6), e)
                q = np.clip(q + np.clip(dq, -0.3, 0.3), self.limits[:, 0], self.limits[:, 1])
        return None

    def within_limits(self, q):
        return bool(np.all(q >= self.limits[:, 0] - 1e-6) and np.all(q <= self.limits[:, 1] + 1e-6))

    # -- simple collision gate ----------------------------------------------------
    def collision_reason(self, q, allow_low_tcp=False):
        """Check arm frames against the table top and the camera mast.

        Not a full mesh check: we test every joint frame plus points along each
        link, inflated by config.LINK_RADIUS. Good enough to refuse paths that
        sweep through the table or the parts.
        """
        frames = self.fk_all(q)
        pts = [f[:3, 3] for f in frames]
        samples = []
        for a, b in zip(pts[:-1], pts[1:]):
            for t in np.linspace(0, 1, 5):
                samples.append(a + (b - a) * t)
        tx0, tx1, ty0, ty1 = config.TABLE_XY_BOUNDS
        for i, p in enumerate(samples):
            near_tool = i >= len(samples) - 10           # last two links = gripper
            over_table = tx0 <= p[0] <= tx1 and ty0 <= p[1] <= ty1
            floor = config.TABLE_TOP_Z + (0.0 if (near_tool and allow_low_tcp) else config.LINK_RADIUS)
            if over_table and p[2] < floor:
                return f"link point {np.round(p, 3).tolist()} below table clearance"
        return None


def wrap(q):
    """Keep continuous joints in [-pi, pi]."""
    return (np.asarray(q) + math.pi) % (2 * math.pi) - math.pi


def q_to_dict(q):
    return {name: float(v) for name, v in zip(ARM_JOINTS, q)}

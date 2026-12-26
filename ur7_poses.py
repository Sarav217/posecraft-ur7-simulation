"""
ur7_poses.py - joint targets for the UR7 + Robotiq 2F-85 pick cycle.

The UR7 now carries a Robotiq 2F-85 gripper bolted to its tool flange
("tool0", no rotation) and a wrist camera beside it (eye-in-hand).
Targets below are for the TCP = the point between the finger pads,
TCP_OFFSET metres out along the tool0 Z axis. The fingers close along
tool0 X, so we turn the wrist until that axis crosses the bracket's
short (35 mm) side.

MuJoCo measured the UR7 sagging 1-2 cm under gravity (2026-12-25 run),
so heights near the table get SAG_COMP added.

Offline only - no Cyberwave connection, no credits. Writes ur7_poses.json.
Run:  .venv/Scripts/python.exe ur7_poses.py
"""

import json
import math
import os
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np

from kinematics import make_T, rot_axis, rot_error, rot_rpy, wrap

UR7_URDF_URL = "https://static.cyberwave.com/media/urdf_projects/universal_robots-ur7/ur7.urdf"
UR7_URDF_FILE = os.path.join("model_ur7", "ur7.urdf")

# Where the UR7 twin sits in the scene (on the "UR7 Pedestal").
UR7_BASE_XYZ = (0.60, 0.85, 0.75)
UR7_JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
              "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]

# Scene facts (metres, world frame).
TABLE_TOP_Z = 0.75
BRACKET_XY, BRACKET_TOP_Z, BRACKET_YAW = (0.55, 0.12), 0.80, math.radians(37.25)   # part is 50 mm tall
METAL_BIN_XY, METAL_BIN_TOP_Z = (0.27, 0.45), 0.76

# Gripper geometry (from the Robotiq 2F-85 URDF): finger pads are centred
# about 13 cm out from the gripper base, and each pad is ~4 cm long.
TCP_OFFSET = 0.13
PAD_HALF = 0.02
SAG_COMP = 0.015        # extra height to cancel the measured gravity sag

# Wrist camera mount on tool0 (same numbers as the scene attachment).
CAM_MOUNT_XYZ = (0.0, 0.075, 0.035)
CAM_MOUNT_QUAT = (0.101, -0.6737, 0.1085, -0.724)   # w, x, y, z

# Grasp height. The Robotiq fingertips are curved at the very end; the flat,
# parallel part of the pads sits about 4 cm up the fingers (narrowest gap at
# z 0.79-0.80 when the fingertip ends rest just above the table). So:
#   * the part must be tall enough to reach the pads (it is now 50 mm), and
#   * the grasp target (GRASP_TCP_Z + SAG_COMP = 0.81) keeps the fingertip ends
#     just off the table. Tested in grasp_height_sweep.py: this holds even with
#     weak contact settings, the old 25 mm part slipped out (fingers only
#     pinched its top corner).
GRASP_TCP_Z = 0.795

# TCP targets (world). All are "tool pointing straight down".
TARGETS = {
    "look":      (BRACKET_XY, BRACKET_TOP_Z + 0.30),   # camera views the part
    "pre_grasp": (BRACKET_XY, GRASP_TCP_Z + 0.12),
    "grasp":     (BRACKET_XY, GRASP_TCP_Z + SAG_COMP),
    "lift":      (BRACKET_XY, GRASP_TCP_Z + 0.15),
    "above_bin": (METAL_BIN_XY, METAL_BIN_TOP_Z + 0.20),
    "drop":      (METAL_BIN_XY, METAL_BIN_TOP_Z + 0.06 + SAG_COMP),
}
GRIPPER_OPEN, GRIPPER_CLOSED = 0.0, 0.8   # robotiq_85_left_knuckle_joint, rad
# Standard UR "elbow up, wrist down" starting guesses for the solver.
SEEDS = [[a, -1.2, 1.6, -1.97, -1.57, 0.0] for a in np.linspace(-math.pi, math.pi, 9)]


class UR7:
    """Forward kinematics + damped-least-squares IK read from the UR7 URDF."""

    def __init__(self, urdf_file):
        root = ET.parse(urdf_file).getroot()
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
        chain, link = [], "tool0"
        while link != "base_link":                 # walk tool0 -> base_link
            j = by_child[link]
            chain.append(j)
            link = j.find("parent").get("link")
        chain.reverse()
        self.steps = []
        for j in chain:
            o = j.find("origin")
            xyz = [float(v) for v in o.get("xyz", "0 0 0").split()]
            rpy = [float(v) for v in o.get("rpy", "0 0 0").split()]
            moving = j.get("type") in ("revolute", "continuous")
            axis = [float(v) for v in j.find("axis").get("xyz").split()] if moving else None
            self.steps.append((make_T(rot_rpy(*rpy), xyz), axis))
        self.T_world_base = make_T(np.eye(3), list(UR7_BASE_XYZ))

    def frames(self, q):
        T, out, i = self.T_world_base.copy(), [], 0
        for origin, axis in self.steps:
            T = T @ origin
            if axis is not None:
                T = T @ make_T(rot_axis(axis, q[i]), [0, 0, 0])
                i += 1
            out.append(T.copy())
        return out

    def fk(self, q):
        return self.frames(q)[-1]

    def jacobian(self, q):
        T, axes, origins, i = self.T_world_base.copy(), [], [], 0
        for origin, axis in self.steps:
            T = T @ origin
            if axis is not None:
                axes.append(T[:3, :3] @ np.asarray(axis))
                origins.append(T[:3, 3].copy())
                T = T @ make_T(rot_axis(axis, q[i]), [0, 0, 0])
                i += 1
        J = np.zeros((6, 6))
        for k, (z, o) in enumerate(zip(axes, origins)):
            J[:3, k], J[3:, k] = np.cross(z, T[:3, 3] - o), z
        return T, J

    def ik(self, T_goal, seeds, iters=300):
        for s in seeds:
            q = np.array(s, float)
            for _ in range(iters):
                T, J = self.jacobian(q)
                e = np.concatenate([T_goal[:3, 3] - T[:3, 3], rot_error(T[:3, :3], T_goal[:3, :3])])
                if np.linalg.norm(e[:3]) < 1e-3 and np.linalg.norm(e[3:]) < 1e-2:
                    return wrap(q)
                q = q + np.clip(J.T @ np.linalg.solve(J @ J.T + 0.05 ** 2 * np.eye(6), e), -0.3, 0.3)
        return None

    def clear_of_table(self, q):
        """Every joint frame of the arm stays at least 3 cm above the tabletop."""
        return all(T[2, 3] > TABLE_TOP_Z + 0.03 for T in self.frames(q)[2:])


def tool_down(xy, z, yaw):
    """Flange pose pointing straight down (tool Z = world -Z), turned by `yaw`."""
    R = rot_rpy(math.pi, 0, 0) @ rot_rpy(0, 0, -yaw)
    return make_T(R, [xy[0], xy[1], z])


def quat_to_R(w, x, y, z):
    """Unit quaternion (w, x, y, z) -> 3x3 rotation matrix."""
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


# Camera optical frame inside the camera body (catalog sensor pose for
# cyberwave/standard-cam): 3.4 cm forward, looks along its optical -Z.
CAM_SENSOR_XYZ = (0.034, 0.0, 0.018)
CAM_SENSOR_QUAT = (-0.5, -0.5, 0.5, 0.5)


def camera_pose(arm, q):
    """World pose (4x4) of the wrist camera's optical frame - used for
    eye-in-hand pose estimation: a point seen by the camera can be moved
    into world coordinates with this matrix."""
    T_mount = make_T(quat_to_R(*CAM_MOUNT_QUAT), list(CAM_MOUNT_XYZ))
    T_sensor = make_T(quat_to_R(*CAM_SENSOR_QUAT), list(CAM_SENSOR_XYZ))
    return arm.fk(q) @ T_mount @ T_sensor


def main():
    if not os.path.exists(UR7_URDF_FILE):
        os.makedirs("model_ur7", exist_ok=True)
        urllib.request.urlretrieve(UR7_URDF_URL, UR7_URDF_FILE)
    arm = UR7(UR7_URDF_FILE)
    yaw = BRACKET_YAW + math.pi / 2      # fingers close across the 35 mm side

    # Home: arm upright, turned toward the bracket, tool pointing down.
    home = [-1.8226, -1.57, 1.57, -1.57, -1.57, 0.0]
    poses, seed = {"home": home}, None
    for name, (xy, tcp_z) in TARGETS.items():
        # Tool points straight down, so the flange sits TCP_OFFSET above the TCP.
        q = arm.ik(tool_down(xy, tcp_z + TCP_OFFSET, yaw), ([seed] if seed is not None else []) + SEEDS)
        if q is None:
            raise SystemExit(f"IK failed for {name}")
        T = arm.fk(q)
        tcp = T[:3, 3] + T[:3, 2] * TCP_OFFSET
        cam = camera_pose(arm, q)
        fingers_ok = tcp[2] - PAD_HALF > TABLE_TOP_Z + 0.003
        ok = arm.clear_of_table(q) and fingers_ok and cam[2, 3] > TABLE_TOP_Z + 0.03
        print(f"{name:10s} tcp={np.round(tcp, 3)}  camera={np.round(cam[:3, 3], 3)}  clear={ok}")
        if not ok:
            raise SystemExit(f"{name}: arm, fingers or camera too close to the table - stopping")
        poses[name], seed = [round(float(v), 4) for v in q], q

    # Where does the wrist camera look from the "look" pose?
    cam = camera_pose(arm, poses["look"])
    ray = -cam[:3, 2]                                    # optical -Z
    hit = cam[:3, 3] + ray * (BRACKET_TOP_Z - cam[2, 3]) / ray[2]
    miss = np.linalg.norm(hit[:2] - np.array(BRACKET_XY))
    print(f"look pose: camera centre ray hits the bracket-top plane {miss * 100:.1f} cm from the bracket")
    with open("ur7_poses.json", "w") as f:
        json.dump({"joints": UR7_JOINTS, "poses_rad": poses, "tcp_offset_m": TCP_OFFSET,
                   "gripper_joint": "robotiq_85_left_knuckle_joint",
                   "gripper_open": GRIPPER_OPEN, "gripper_closed": GRIPPER_CLOSED}, f, indent=1)
    print("Wrote ur7_poses.json")


if __name__ == "__main__":
    main()

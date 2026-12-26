"""
pose_ur7.py - 6D pose of the L-bracket from ONE wrist-camera image (UR7, eye-in-hand).

The wrist camera gives colour only (no depth), so we use one known fact:
the bracket lies flat on the table, so its top face is the plane
z = BRACKET_TOP_Z. Every pixel of the bracket is a ray from the camera;
where that ray meets the plane is a real 3D point on the bracket.

Steps
  1. find grey pixels that do not look like the table (colour far from the
     table's typical colour, low saturation), split them into blobs
  2. turn each blob into 3D points on the top-face plane (camera pose from
     forward kinematics: ur7_poses.camera_pose)
  3. measure each blob (PCA -> long axis, length, width); keep the blob whose
     size matches the L-bracket in config.PART_LIBRARY
  4. 6D pose = centre (x, y, z) + yaw from the long axis; roll = pitch = 0
     because the part lies flat (an assumption, checked by the size match)

estimate_bracket_pose() is pure maths (no network) so it can be tested
offline on a MuJoCo render; run_pose_pick() is the Cyberwave SDK part.
"""
import math

import numpy as np
from scipy import ndimage

import config

TABLE_TOP_Z = 0.75
BRACKET_DIMS = config.PART_LIBRARY["l_bracket"]["dims"]     # (0.090, 0.035, 0.050) m
BRACKET_TOP_Z = TABLE_TOP_Z + BRACKET_DIMS[2]               # 0.80
WRIST_VFOV_DEG = 58.72          # wrist camera vertical field of view (scene file)
COLOUR_DIFF = 8                 # how different from the table a pixel must be (0-255 scale);
                                # the bracket is grey on a grey table, its lit end differs by only ~10
MAX_SATURATION = 0.25           # grey pixels only (0 = grey, 1 = pure colour)
SIZE_TOLERANCE = 0.012          # m; length/width may differ this much from the library


def pixel_rays(h, w, vfov_deg):
    """Unit-free ray direction for every pixel, in the camera frame.

    Cyberwave/MuJoCo cameras look along their own -Z with +Y up and +X right.
    """
    f = (h / 2) / math.tan(math.radians(vfov_deg) / 2)          # focal length in pixels
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    return np.stack([(u - w / 2) / f, -(v - h / 2) / f, -np.ones_like(u)], axis=-1)


def rays_to_plane(rays_cam, cam_T, plane_z):
    """Where each camera ray hits the horizontal plane z = plane_z (world xyz)."""
    d = rays_cam @ cam_T[:3, :3].T                 # ray directions in the world
    o = cam_T[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (plane_z - o[2]) / d[..., 2]
    t = np.where(t > 0, t, np.nan)                 # only points in front of the camera
    return o + d * t[..., None]


def estimate_bracket_pose(bgr, cam_T, vfov_deg=WRIST_VFOV_DEG, plane_z=BRACKET_TOP_Z):
    """BGR image (HxWx3 uint8, as the SDK returns) + camera pose -> pose dict or None.

    Returned dict: centre (x, y, z of the part centre), yaw (rad, long axis),
    R (3x3 rotation), dims_measured (length, width), pixels, score.
    """
    img = np.asarray(bgr, float)
    h, w = img.shape[:2]

    # 1. pixels that are not table: far from the median colour of the image
    #    (the table fills most of the view from the look pose)
    table = np.median(img.reshape(-1, 3), axis=0)
    diff = np.linalg.norm(img - table, axis=-1)
    # the bracket is grey metal: drop strongly coloured pixels so a touching
    # coloured part (blue housing, yellow shaft) does not merge into its blob
    saturation = (img.max(axis=-1) - img.min(axis=-1)) / np.maximum(img.max(axis=-1), 1)
    mask = (diff > COLOUR_DIFF) & (saturation < MAX_SATURATION)
    mask = ndimage.binary_opening(mask, iterations=2)
    labels, n = ndimage.label(mask)

    # 2. every pixel -> a 3D point on the bracket's top-face plane
    world = rays_to_plane(pixel_rays(h, w, vfov_deg), cam_T, plane_z)

    best = None
    for k in range(1, n + 1):
        pix = labels == k
        if pix.sum() < 150:                         # too small to be the bracket
            continue
        if pix[0].any() or pix[-1].any() or pix[:, 0].any() or pix[:, -1].any():
            continue                                # cut off by the image edge
        pts = world[pix][:, :2]
        pts = pts[~np.isnan(pts).any(axis=1)]
        if len(pts) < 150:
            continue
        # 3. size and heading from PCA of the footprint
        c = pts.mean(axis=0)
        _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
        local = (pts - c) @ vt.T
        length, width = np.percentile(local, 99.5, axis=0) - np.percentile(local, 0.5, axis=0)
        err = max(abs(length - BRACKET_DIMS[0]), abs(width - BRACKET_DIMS[1]))
        if err > SIZE_TOLERANCE:
            continue
        # The blob outline includes side walls seen at an angle; using the
        # middle of the outline (not the mean) is less biased by them.
        lo, hi = np.percentile(local, 0.5, axis=0), np.percentile(local, 99.5, axis=0)
        c = c + ((lo + hi) / 2) @ vt
        if best is None or err < best["score"]:
            yaw = math.atan2(vt[0, 1], vt[0, 0])
            yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2    # a box looks the same turned 180 deg
            best = {"centre": np.array([c[0], c[1], plane_z - BRACKET_DIMS[2] / 2]),
                    "yaw": yaw,
                    "R": np.array([[math.cos(yaw), -math.sin(yaw), 0],
                                   [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]]),
                    "dims_measured": (float(length), float(width)),
                    "pixels": pix, "score": float(err)}
    return best


# ====================================================================== SDK run
# Cyberwave SDK 0.7.8 calls (same verified pattern as robot.py):
#   twin.set_joints({...}, degrees=False), twin.get_joints(),
#   twin.camera["color_camera"].get_frame("numpy")  -> BGR uint8 image
UR7_TWIN = "7d7ab587-d8cd-46f7-ba8d-82c31146d60f"
GRIPPER_TWIN = "6665dad2-4128-415c-857b-d76c0c32a56a"
WRIST_CAM_TWIN = "a0de1d27-924b-46cb-895c-ddc4a763a331"
WRIST_SENSOR = "color_camera"
KNUCKLE = "robotiq_85_left_knuckle_joint"


def run_pose_pick(mode):
    """Look -> estimate 6D pose -> grasp where the part really is -> bin."""
    import json
    import time

    import cv2
    from robot import connect, stop_simulation      # explicit mode + key from the env var
    from ur7_poses import UR7, UR7_URDF_FILE, camera_pose
    from grasp_ur7 import plan_from_pose

    if mode != "simulation":
        # Checked before connecting: playground has no camera images.
        raise SystemExit("The pose step needs camera images, which only --mode simulation has.")
    P = json.load(open("ur7_poses.json"))
    joints, Q = P["joints"], P["poses_rad"]
    arm_model = UR7(UR7_URDF_FILE)
    cw = connect(mode)                              # mode is always "playground" or "simulation"
    try:
        arm = cw.twin(twin_id=UR7_TWIN)
        gripper = cw.twin(twin_id=GRIPPER_TWIN)
        cam = cw.twin(twin_id=WRIST_CAM_TWIN)

        def move(q, steps=1, settle=3.0):
            """Joint move in radians. steps > 1 = small steps (used while holding the part)."""
            start = np.array(arm_now(q), float)
            for k in range(1, steps + 1):
                target = start + (np.array(q) - start) * k / steps
                arm.set_joints({n: float(v) for n, v in zip(joints, target)}, degrees=False)
                time.sleep(0.25 if k < steps else settle)

        def arm_now(fallback):
            try:
                js = arm.get_joints()
                return [js[n] for n in joints]
            except Exception:
                return fallback

        def grip(angle):
            gripper.set_joints({KNUCKLE: angle}, degrees=False)
            time.sleep(2.0)

        move(Q["home"], settle=4); grip(0.0)
        move(Q["look"], settle=3)

        # ---- 6D pose from the wrist camera
        bgr = cam.camera[WRIST_SENSOR].get_frame("numpy")
        if bgr is None:
            raise SystemExit("No wrist-camera frame received.")
        cv2.imwrite("ur7_wrist_look.png", bgr)
        q_look = arm_now(Q["look"])                 # measured joints -> exact camera pose
        est = estimate_bracket_pose(bgr, camera_pose(arm_model, q_look))
        if est is None:
            raise SystemExit("Bracket not found in the wrist image (saved ur7_wrist_look.png).")
        x, y, z = est["centre"]
        print(f"6D pose: x={x:.3f} y={y:.3f} z={z:.3f} m, roll=0 pitch=0 yaw={math.degrees(est['yaw']):+.1f} deg "
              f"(measured {est['dims_measured'][0]*1000:.0f}x{est['dims_measured'][1]*1000:.0f} mm)")

        plan = plan_from_pose(arm_model, (x, y), est["yaw"], seed=q_look)
        if plan is None:
            raise SystemExit("No safe grasp for that pose (IK or table clearance) - not moving.")

        # ---- grasp where the part actually is, then the usual bin drop
        move(plan["pre_grasp"], settle=4); move(plan["grasp"], settle=3)
        grip(0.8)
        move(plan["lift"], steps=6); move(Q["above_bin"], steps=6, settle=4); move(Q["drop"], steps=6)
        grip(0.0)
        move(Q["home"], settle=4)
        print("Pose-guided pick finished.")
    finally:
        if mode == "simulation":
            stop_simulation(cw)                     # always stop to save credits


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="UR7 6D-pose-guided pick of the L-bracket")
    ap.add_argument("--mode", required=True, choices=["playground", "simulation"],
                    help="always explicit - never the SDK's 'live' default")
    run_pose_pick(ap.parse_args().mode)

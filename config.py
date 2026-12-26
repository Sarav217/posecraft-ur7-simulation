"""
config.py - every POSECRAFT setting in one place.

The Cyberwave API key is NEVER stored here: it is read from the
CYBERWAVE_API_KEY environment variable.
"""

import math

# --- Cyberwave scene ---------------------------------------------------------
ENVIRONMENT_ID = "701348f3-ee4d-4ab0-81a6-70fea7a01dc2"      # "POSECRAFT Workcell"
ARM_ID = "284fe989-0d36-46c3-bad1-122dbe862f43"              # Kinova Gen3 6-DoF + Robotiq 2F-85
OVERHEAD_CAM_ID = "60d367a3-83bc-4206-a6f4-30e2d83cafef"     # RealSense D455

# Always explicit. "playground" = free, no camera images.
# "simulation" = MuJoCo physics + RGB-D images, costs credits (~0.6/hour).
MODE = "simulation"
SIM_DURATION_S = 900
SIM_READY_TIMEOUT_S = 300

# --- Arm geometry (from the scene + URDF) ------------------------------------
URDF_GLOB = "model/*kinova_gen3_6dof*.urdf"
URDF_URL = ("https://static.cyberwave.com/media/urdf_projects/cyberwave-kinovagenecc/"
            "urdf/kinova_gen3_6dof_vision_robotiq2f85.urdf")
ARM_BASE_XYZ = (0.0, 0.0, 0.75)    # arm sits on the pedestal
ARM_BASE_YAW = 0.0
TCP_OFFSET = 0.13                  # end_effector_link -> middle of finger pads (m)
GRIPPER_MAX_OPENING = 0.085        # Robotiq 2F-85
GRIPPER_FINGER_DEPTH = 0.022       # how far the pads reach over a part
LINK_RADIUS = 0.06                 # inflate links for the table check
IK_SEEDS = [
    [0.0, 0.35, 2.0, 0.0, 0.8, 1.57],
    [0.3, 0.6, 1.8, 0.0, 0.7, 1.57],
    [-0.3, 0.6, 1.8, 0.0, 0.7, 1.57],
    [0.0, -0.35, -2.0, 0.0, -0.8, 1.57],
]
HOME_Q = [0.0, -0.35, -2.0, 0.0, -0.8, 1.57]     # arm up, out of the camera view (verified in ik_check.py)

# --- Workcell ------------------------------------------------------------------
TABLE_TOP_Z = 0.75
TABLE_XY_BOUNDS = (0.15, 1.05, -0.65, 0.65)
PICK_ZONE = (0.38, 0.72, -0.28, 0.25)            # x0, x1, y0, y1 where parts lie
BINS = {                                          # drop centre (x, y) on the table
    "metal":   (0.27, 0.45),
    "housing": (0.40, -0.45),
    "reject":  (0.52, 0.40),
}
BIN_PAD_COLOURS = {"metal": "green", "housing": "blue", "reject": "red"}   # for calibration

# --- Overhead RGB-D camera ----------------------------------------------------
# Camera pose in the world. Optical frame: x right, y down, z forward (into scene).
OVERHEAD_CAM_POS = (0.615, -0.008, 1.75)   # lens position after the 2026-12-25 re-aim
OVERHEAD_CAM_R = [[1, 0, 0],      # columns are the optical x, y, z axes in world
                  [0, -1, 0],     #   x -> world +X, y -> world -Y, z -> world -Z (down)
                  [0, 0, -1]]     # (checked against the MuJoCo export, top of image = +Y)
OVERHEAD_DEPTH_SENSOR = "depth_camera"
OVERHEAD_DEPTH_POS = (0.645, -0.008, 1.75)  # depth lens sits 3 cm from the colour lens (MuJoCo export)
OVERHEAD_COLOR_SENSOR = "color_camera"
DEPTH_VFOV_DEG = 57.0             # from the catalog sensor profile
COLOR_VFOV_DEG = 65.0

WRIST_COLOR_SENSOR = "wrist_color_camera"
WRIST_DEPTH_SENSOR = "wrist_depth_camera"

# --- Perception -----------------------------------------------------------------
MIN_OBJECT_HEIGHT = 0.006         # points this far above the table are "object"
MIN_BLOB_PIXELS = 40
MAX_PART_HEIGHT = 0.10            # anything higher above the table is arm/held part
MAX_DEPTH_M = 2.5

# --- Part library (what we expect to see) -----------------------------------------
# dims = sorted (long, mid, short) in metres; colour = HSV hue range name.
PART_LIBRARY = {
    "l_bracket":      {"dims": (0.090, 0.035, 0.050), "bin": "metal"},   # 50 mm tall so the Robotiq pads (4 cm up the fingers) can grip it
    "gear_blank":     {"dims": (0.045, 0.045, 0.055), "bin": "metal"},   # dia 45 x 55 mm: held 6/6 offline by the 2F-85
    "hex_shaft":      {"dims": (0.100, 0.018, 0.018), "bin": "metal"},   # stands upright (100 mm tall) so the pads can grip it
    "sensor_housing": {"dims": (0.050, 0.045, 0.040), "bin": "housing"},
    "cover_plate":    {"dims": (0.070, 0.045, 0.008), "bin": "housing"},
}
DIM_TOLERANCE = 0.012             # metres, per dimension
MIN_CLASS_CONFIDENCE = 0.6        # below this -> "unknown" -> reject bin

# --- Grasp & motion -------------------------------------------------------------
APPROACH_HEIGHT = 0.12            # pre-grasp distance above the grasp point
LIFT_HEIGHT = 0.15
PLACE_HEIGHT = 0.06               # release height above the bin pad
MAX_TILT_FOR_TOPDOWN = math.radians(20)
MAX_TILT_FOR_GRASP = math.radians(45)
LINEAR_STEPS = 8                  # joint waypoints for straight-line moves
MOVE_SETTLE_S = 1.5
JOINT_TOLERANCE_RAD = math.radians(3)

# --- Verification & recovery -------------------------------------------------------
GRIPPER_EMPTY_KNUCKLE = 0.75      # knuckle angle (rad) when closed on nothing
MAX_ATTEMPTS_PER_PART = 3
MAX_CYCLES = 12                   # safety stop for the whole run
MAX_REACH = 0.70                  # top-down reach ring measured in ik_check (m)
MIN_REACH = 0.25
PLACE_CHECK_RADIUS = 0.12

LOG_FILE = "posecraft_log.csv"
SNAPSHOT_DIR = "snapshots"

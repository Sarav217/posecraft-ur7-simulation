"""
pick_part.py - pick the part YOU choose, using its live 6D pose.

    python pick_part.py --part gear --mode simulation
    python pick_part.py --list --mode simulation      # just scan + print, no arm motion

What happens
  1. Connect to Cyberwave with an explicit mode (never the "live" default).
     The API key is read only from the CYBERWAVE_API_KEY environment variable.
  2. Park the arm out of the overhead camera's view, open the gripper.
  3. Read ONE overhead depth frame (float32 metres) and run pick_any.scan():
     every part on the table gets a 6D pose + label.
  4. find_part() picks the part you asked for; plan_pick() turns its pose
     into UR7 joint targets (same code the offline MuJoCo test passed 5/5 with).
  5. Move in small steps: home -> approach -> pre-grasp -> grasp -> close ->
     lift -> over the right bin -> lower -> open -> home -> park.
  6. The simulation is ALWAYS stopped at the end (finally:), to save credits.

SDK calls used (all checked in the installed cyberwave package):
  Cyberwave(...), cw.affect(...)                    via robot.connect()
  cw.twin(twin_id=...)
  twin.set_joints({...}, degrees=False)             joint targets in radians
  twin.get_joints()
  twin.camera["depth_camera"].get_frame("numpy", source="mqtt")
      -> float32 HxW depth in metres (DepthSensorHandle.get_frame)
  cw.environments.simulations.get_active(...).stop()  via robot.stop_simulation()
"""
import argparse
import time

import numpy as np

import config
from pick_any import CHOICES, HOME, PARK, find_part, plan_pick, scan
from ur7_poses import UR7, UR7_URDF_FILE

UR7_TWIN = "7d7ab587-d8cd-46f7-ba8d-82c31146d60f"
GRIPPER_TWIN = "6665dad2-4128-415c-857b-d76c0c32a56a"
KNUCKLE = "robotiq_85_left_knuckle_joint"
UR7_JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
              "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
STEP_S = 0.25                 # pause between small steps (same as the offline test)
MAX_DEPTH_STEP_M = 0.005      # depth finer than 5 mm is needed to see part tops


def read_depth(cam):
    """One overhead depth frame in metres, or stop with a clear message.

    The MQTT stream carries real millimetres. The default REST path is an
    8-bit grey picture (about 19 mm per grey level) - too coarse, so refuse it.
    """
    handle = cam.camera[config.OVERHEAD_DEPTH_SENSOR]
    depth = None
    for _ in range(10):                            # first frame can take a moment
        depth = handle.get_frame("numpy", source="mqtt")
        if depth is not None:
            break
        time.sleep(1.0)
    if depth is None:
        raise SystemExit("No depth frame from the overhead camera (MQTT /depth). Not moving.")
    depth = np.asarray(depth, dtype=float)
    levels = np.unique(np.round(depth[np.isfinite(depth)], 4))
    step = float(np.min(np.diff(levels))) if len(levels) > 1 else 1.0
    if step > MAX_DEPTH_STEP_M:
        raise SystemExit(f"Depth too coarse ({step*1000:.0f} mm steps) for 6D pose. Not moving.")
    return depth


def run(part_choice, mode, list_only=False):
    from robot import connect, stop_simulation      # explicit mode + key from env var

    if mode != "simulation":
        # Checked before connecting: playground has no camera images.
        raise SystemExit("6D pose needs camera frames, which only --mode simulation has.")
    arm_model = UR7(UR7_URDF_FILE)
    cw = connect(mode)                              # starts (or reuses) the sim
    try:
        arm = cw.twin(twin_id=UR7_TWIN)
        gripper = cw.twin(twin_id=GRIPPER_TWIN)
        cam = cw.twin(twin_id=config.OVERHEAD_CAM_ID)

        def now(fallback):
            """Measured arm joints (radians), or the fallback if none arrive."""
            try:
                js = arm.get_joints()
                return [float(js[n]) for n in UR7_JOINTS]
            except Exception:
                return list(fallback)

        def go(q, steps=1, settle=2.0):
            """Move to q (radians) in `steps` small steps, then wait `settle` s."""
            start = np.array(now(q))
            for k in range(1, steps + 1):
                target = start + (np.array(q) - start) * k / steps
                arm.set_joints({n: float(v) for n, v in zip(UR7_JOINTS, target)}, degrees=False)
                time.sleep(STEP_S if k < steps else settle)

        def grip(angle, wait):
            gripper.set_joints({KNUCKLE: angle}, degrees=False)   # 0 = open, 0.8 = closed
            time.sleep(wait)

        # ---- 1. clear the camera's view and look
        grip(0.0, 1.5)
        go(PARK, 1, 4)
        depth = read_depth(cam)
        parts = scan(depth, config.DEPTH_VFOV_DEG, np.array(config.OVERHEAD_DEPTH_POS))
        print(f"Found {len(parts)} part(s):")
        for p in parts:
            x, y, z = p.centre
            print(f"  {p.label:15s} conf {p.confidence:.2f}  at ({x:.3f}, {y:.3f}, {z:.3f}) m"
                  f"  yaw {np.degrees(p.yaw):+.1f} deg")
        if list_only:
            return

        # ---- 2. the part you chose -> its 6D pose -> joint plan
        part = find_part(parts, part_choice)
        if part is None:
            raise SystemExit(f"No '{part_choice}' found on the table. Not moving.")
        plan, why = plan_pick(arm_model, part, part_choice, seed=HOME)
        if plan is None:
            raise SystemExit(f"Cannot pick {part_choice}: {why}. Not moving.")
        print(f"Picking {part_choice} -> {CHOICES[part_choice]['bin']} bin")

        # ---- 3. pick and place, small steps so nothing on the table is swept
        go(HOME, 1, 4)
        go(plan["approach"], 4, 2)
        go(plan["pre_grasp"], 3, 2)
        go(plan["grasp"], 3, 3)
        for angle in (0.6, 0.7, 0.75):              # close gently: a snap can flick a thin part over
            grip(angle, 0.5)
        grip(0.8, 2.0)
        go(plan["lift"], 6, 3)
        go(plan["above_bin"], 18, 4)                # slow swing, so the part does not pivot
        go(plan["drop"], 6, 3)
        grip(0.0, 1.5)
        go(plan["above_bin"], 3, 1.5)               # straight up before going home
        go(HOME, 1, 4)
        go(PARK, 1, 4)
        print(f"Done: {part_choice} placed in the {CHOICES[part_choice]['bin']} bin.")
    finally:
        stop_simulation(cw)                         # always stop to save credits


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="UR7: pick the chosen part by its 6D pose")
    ap.add_argument("--part", choices=sorted(CHOICES), default="bracket")
    ap.add_argument("--mode", required=True, choices=["playground", "simulation"],
                    help="always explicit - never the SDK's 'live' default")
    ap.add_argument("--list", action="store_true", help="scan and print parts only")
    a = ap.parse_args()
    run(a.part, a.mode, a.list)

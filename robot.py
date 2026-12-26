"""
robot.py - everything that talks to Cyberwave (SDK 0.7.8 calls, verified in
the installed package - nothing invented).

  connect(mode)            Cyberwave(...) + cw.affect(mode)   (mode always explicit)
  Cell.move(q)             twin.set_joints({...}, degrees=False) then waits on get_joints()
  Cell.open()/close()      Robotiq knuckle joint via set_joints (+ twin.gripper as backup)
  Cell.knuckle()           measured knuckle angle -> used to verify a grasp
  Cell.depth()/rgb()       overhead camera: twin.camera['<sensor>'].get_frame("numpy")
"""

import os
import time

import numpy as np

import config
from kinematics import ARM_JOINTS

KNUCKLE = "robotiq_85_left_knuckle_joint"
KNUCKLE_OPEN, KNUCKLE_CLOSED = 0.0, 0.8


def connect(mode):
    """Connect with an explicit mode ("playground" or "simulation")."""
    if mode not in ("playground", "simulation"):
        raise ValueError("mode must be 'playground' or 'simulation' (never the 'live' default)")
    api_key = os.environ.get("CYBERWAVE_API_KEY")
    if not api_key:
        raise SystemExit("Set the CYBERWAVE_API_KEY environment variable first.")
    from cyberwave import Cyberwave
    cw = Cyberwave(api_key=api_key, environment_id=config.ENVIRONMENT_ID, mode=mode)
    if mode == "simulation":
        # Starts (or reuses) the MuJoCo run - this is the step that costs credits.
        cw.affect("simulation", environment_id=config.ENVIRONMENT_ID, duration=config.SIM_DURATION_S)
        sim = cw.environments.simulations.get_active(config.ENVIRONMENT_ID)
        if sim is not None:
            sim.wait_until_active(timeout=config.SIM_READY_TIMEOUT_S)
    else:
        cw.affect("playground", environment_id=config.ENVIRONMENT_ID)
    return cw


def stop_simulation(cw):
    """Always called at the end of a run to save credits."""
    try:
        sim = cw.environments.simulations.get_active(config.ENVIRONMENT_ID)
        if sim is not None:
            sim.stop()
            print("Simulation stopped.")
    except Exception as exc:                       # never hide the original error
        print("WARNING: could not stop simulation:", exc)


class Cell:
    def __init__(self, cw, mode):
        self.cw, self.mode = cw, mode
        self.arm = cw.twin(twin_id=config.ARM_ID)
        self.cam = cw.twin(twin_id=config.OVERHEAD_CAM_ID)
        self.q = np.array(config.HOME_Q, float)        # last commanded joints

    # ---------------------------------------------------------------- motion
    def joints(self):
        """Measured arm joints (rad) - falls back to last command if no feedback."""
        try:
            js = self.arm.get_joints(timeout=3.0)
            return np.array([js[n] for n in ARM_JOINTS], float)
        except Exception:
            return self.q.copy()

    def move(self, q, timeout=8.0):
        """Command one joint target and wait until it is reached. Returns error (rad)."""
        self.arm.set_joints({n: float(v) for n, v in zip(ARM_JOINTS, q)}, degrees=False)
        self.q = np.array(q, float)
        t0, err = time.time(), None
        while time.time() - t0 < timeout:
            time.sleep(0.25)
            err = float(np.max(np.abs(self.joints() - self.q)))
            if err < config.JOINT_TOLERANCE_RAD:
                return err
        return err

    def follow(self, path):
        """Send a list of joint waypoints; returns worst tracking error."""
        worst = 0.0
        for q in path:
            e = self.move(q)
            worst = max(worst, e if e is not None else 0.0)
        return worst

    # ---------------------------------------------------------------- gripper
    def open(self):
        self.arm.set_joints({KNUCKLE: KNUCKLE_OPEN}, degrees=False)
        time.sleep(config.MOVE_SETTLE_S)

    def close(self):
        self.arm.set_joints({KNUCKLE: KNUCKLE_CLOSED}, degrees=False)
        try:
            self.arm.gripper.grip(0.6)                 # drivers that use the grip command
        except Exception:
            pass
        time.sleep(config.MOVE_SETTLE_S)

    def knuckle(self):
        try:
            return float(self.arm.get_joints(timeout=3.0)[KNUCKLE])
        except Exception:
            return None

    # ---------------------------------------------------------------- sensing
    def depth(self):
        """Overhead depth frame as float32 HxW metres (simulation mode only)."""
        if self.mode != "simulation":
            return None
        return np.asarray(self.cam.camera[config.OVERHEAD_DEPTH_SENSOR].get_frame("numpy"), float)

    def rgb(self):
        if self.mode != "simulation":
            return None
        try:
            return np.asarray(self.cam.camera[config.OVERHEAD_COLOR_SENSOR].get_frame("numpy"))
        except Exception:
            return None

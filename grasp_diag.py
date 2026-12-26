"""
grasp_diag.py - find out WHY the gripper closes on nothing.

What it does (simulation only, about 1 minute of MuJoCo, ~0.01 credits):
  1. Starts the POSECRAFT simulation   (mode="simulation", set explicitly)
  2. Moves home -> pre-grasp -> grasp  (same poses as the POSECRAFT Pick Cycle workflow)
  3. Records joints 5x per second while holding at the grasp, while the
     gripper closes, and while lifting
  4. ALWAYS stops the simulation at the end, even after an error
  5. Prints a verdict and writes every sample to grasp_diag.csv

How to read the result:
  * Gripper knuckle stalls well below 0.8 (e.g. ~0.4) -> fingers touched the
    bracket: contact works, the hold failed (friction / force problem).
  * Knuckle runs all the way to 0.8 AND the fingertips were at bracket
    height (below its top at z=0.775 m) -> fingers passed THROUGH the part:
    the gripper/part collision is not working in this simulation.
  * Knuckle runs to 0.8 but the fingertips were above 0.775 m -> it is a
    height problem: the grasp pose needs to go lower.

Limitation: the Cyberwave Python SDK 0.7.8 has no call that reads a scene
object's live position, so the bracket itself cannot be tracked here. The
fingertip height is computed from the MEASURED joints with our own forward
kinematics (kinematics.py) and compared with the bracket's known geometry.

Run:   .venv/Scripts/python.exe grasp_diag.py
Needs: CYBERWAVE_API_KEY in the environment (read only from there, never printed).
"""

import csv
import time

import numpy as np

import config
import robot
from kinematics import ARM_JOINTS, Arm

MODE = "simulation"                 # explicit - never rely on the "live" default
config.SIM_DURATION_S = 300         # cap this run at 5 minutes (we stop it far sooner)

# Bracket geometry in the scene (box 90 x 35 x 25 mm lying on the table).
TABLE_TOP_Z = config.TABLE_TOP_Z    # 0.750 m
BRACKET_TOP_Z = TABLE_TOP_Z + 0.025 # 0.775 m

# Joint targets in RADIANS, identical to the workflow (wrist turned 180 deg).
HOME = config.HOME_Q
PRE_GRASP = [-0.2104, 0.7697, -1.2926, 0.0001, -1.0789, -1.1411]
GRASP = [-0.2129, 0.9621, -1.3745, -0.0010, -0.8095, -1.1405]   # sag-compensated
LIFT = [-0.2104, 0.7378, -1.2495, 0.0000, -1.1543, -1.1410]

KNUCKLE = robot.KNUCKLE
SAMPLE_PERIOD_S = 0.2


def read_state(cell):
    """One sample: measured arm joints plus gripper position/velocity/effort."""
    view = cell.arm.get_joints(what_data=("position", "velocity", "effort"), timeout=3.0)
    pos, vel, eff = view["position"], view["velocity"], view["effort"]
    q = np.array([pos[n] for n in ARM_JOINTS], float)
    return q, float(pos[KNUCKLE]), float(vel[KNUCKLE]), float(eff[KNUCKLE])


def record(cell, arm_model, phase, seconds, rows, t0):
    """Sample for `seconds`, appending rows of (time, phase, tcp z, knuckle ...)."""
    end = time.time() + seconds
    while time.time() < end:
        try:
            q, k_pos, k_vel, k_eff = read_state(cell)
            tcp = arm_model.fk(q)[:3, 3]          # middle of the finger pads
            rows.append({
                "t_s": round(time.time() - t0, 2),
                "phase": phase,
                "tcp_x": round(tcp[0], 4), "tcp_y": round(tcp[1], 4), "tcp_z": round(tcp[2], 4),
                "knuckle": round(k_pos, 4), "knuckle_vel": round(k_vel, 4),
                "knuckle_effort": round(k_eff, 4),
                **{n: round(v, 4) for n, v in zip(ARM_JOINTS, q)},
            })
        except Exception as exc:                  # a missed sample is not fatal
            print("  (sample skipped:", exc, ")")
        time.sleep(SAMPLE_PERIOD_S)


def verdict(rows):
    """Turn the samples into a plain-English answer."""
    hold = [r for r in rows if r["phase"] == "hold_at_grasp"]
    close = [r for r in rows if r["phase"] == "closing"]
    if not hold or not close:
        return "Not enough samples to decide - check the CSV."
    tcp_z = float(np.median([r["tcp_z"] for r in hold]))
    final_k = close[-1]["knuckle"]
    depth_mm = (BRACKET_TOP_Z - tcp_z) * 1000
    print(f"\nPad centre at grasp: z = {tcp_z:.4f} m  "
          f"({depth_mm:+.1f} mm below the bracket top at {BRACKET_TOP_Z:.3f} m)")
    print(f"Gripper knuckle at end of closing: {final_k:.3f}  (0 = open, 0.8 = fully shut)")
    if final_k < 0.7:
        return "CONTACT: the fingers stopped on the bracket. Grip/hold is the problem (force or friction)."
    if depth_mm > 5:
        return ("PASS-THROUGH: fingers were at bracket height yet closed fully. "
                "Gripper-to-part collision is not working in this simulation.")
    return "TOO HIGH: fingers closed above the bracket. Lower the grasp pose."


def main():
    arm_model = Arm()
    rows, cw = [], None
    try:
        print("Starting simulation (this is the step that costs credits)...")
        cw = robot.connect(MODE)
        cell = robot.Cell(cw, MODE)
        t0 = time.time()

        print("Home, gripper open");  cell.open(); cell.move(HOME, timeout=5)
        print("Pre-grasp");            cell.move(PRE_GRASP, timeout=5)
        print("Descend to grasp");     cell.move(GRASP, timeout=5)
        record(cell, arm_model, "hold_at_grasp", 3.0, rows, t0)

        print("Close gripper")
        cell.arm.set_joints({KNUCKLE: robot.KNUCKLE_CLOSED}, degrees=False)
        record(cell, arm_model, "closing", 5.0, rows, t0)

        print("Lift")
        cell.arm.set_joints({n: float(v) for n, v in zip(ARM_JOINTS, LIFT)}, degrees=False)
        record(cell, arm_model, "lifting", 2.5, rows, t0)
    finally:
        if cw is not None:
            robot.stop_simulation(cw)             # always, to save credits

    if rows:
        with open("grasp_diag.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} samples to grasp_diag.csv")
    print("\nVERDICT:", verdict(rows))


if __name__ == "__main__":
    main()

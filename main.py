"""
main.py - POSECRAFT closed loop:  PERCEIVE -> POSE -> GRASP -> IK -> ACT -> VERIFY -> RECOVER

Run modes (always explicit):
  python main.py --offline          free: synthetic RGB-D + kinematic twin (synth.py)
  python main.py --mode playground  free: real Cyberwave twin moves, but NO camera
                                    -> uses the scene's known part poses instead of vision
  python main.py --mode simulation  MuJoCo physics + overhead RGB-D (costs credits;
                                    the simulation is always stopped at the end)

Verification after every pick:
  V1 grasp   - gripper knuckle stalls before fully closed  -> part is between fingers
  V2 lift    - re-scan: the part is gone from where it was   -> it came up with us
  V3 place   - re-scan the bin: a new blob is there          -> delivered
Recovery ladder (per part, up to MAX_ATTEMPTS_PER_PART):
  R1 missed/slipped  -> re-perceive (the part may have moved) and try the NEXT
                        ranked grasp candidate
  R2 no valid grasp  -> nudge: push the part 4 cm toward the arm with the closed
                        gripper to un-tilt / separate it, then re-perceive
  R3 still failing   -> leave it, flag "needs human", continue with the others
  Unknown / low-confidence parts go to the reject bin.
"""

import argparse
import csv
import math
import os
import time

import numpy as np

import config
import perception
from grasp import plan_grasps, plan_place, linear_path
from kinematics import Arm, make_T, top_down_rotation


def log_row(row):
    new = not os.path.exists(config.LOG_FILE)
    with open(config.LOG_FILE, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def same_spot(p, q, tol=0.03):
    return math.hypot(p[0] - q[0], p[1] - q[1]) < tol


def bin_zone(name, half=0.13):
    bx, by = config.BINS[name]
    return (bx - half, bx + half, by - half, by + half)


class Controller:
    def __init__(self, cell, arm: Arm, get_depth, get_rgb=lambda: None):
        self.cell, self.arm = cell, arm
        self.get_depth, self.get_rgb = get_depth, get_rgb
        self._init_state()

    def perceive(self, **kw):
        return perception.detect_parts(self.get_depth(), self.get_rgb(), **kw)

    def bin_volume(self, name):
        return perception.zone_volume(self.get_depth(), bin_zone(name), config.TABLE_TOP_Z + 0.01)

    def _init_state(self):
        self.bin_count = {b: 0 for b in config.BINS}
        self.stats = {"picked": 0, "grasp_fail": 0, "recovered": 0, "nudges": 0, "skipped": 0, "rejects": 0}
        self.give_up = []          # xy of parts we gave up on
        self.nudged = {}           # coarse xy -> nudge count (max 2 per spot)

    # ------------------------------------------------------------- steps
    def go_home(self):
        self.cell.open()
        self.cell.move(config.HOME_Q)

    def bin_for(self, part):
        if part.label == "unknown" or part.confidence < config.MIN_CLASS_CONFIDENCE:
            return "reject"
        return config.PART_LIBRARY[part.label]["bin"]

    def nudge(self, part):
        """R2: push the part toward the arm to flatten / separate it."""
        d = -part.centre[:2] / np.linalg.norm(part.centre[:2])       # toward the base
        start = np.array([*(part.centre[:2] - d * 0.05), config.TABLE_TOP_Z + 0.02])
        end = start + np.array([*(d * 0.09), 0.0])
        R = top_down_rotation(math.atan2(d[1], d[0]) + math.pi / 2)
        above = self.arm.ik(make_T(R, start + [0, 0, 0.10]), seed=self.cell.q)
        if above is None:
            return False
        push = linear_path(self.arm, make_T(R, start), make_T(R, end), above, steps=5)
        if push is None:
            return False
        self.cell.close()
        self.cell.follow([above] + push + [above])
        self.cell.open()
        self.stats["nudges"] += 1
        return True

    def try_part(self, part):
        """Pick-and-place one part with verification + recovery. Returns status."""
        target_bin = self.bin_for(part)
        print(f"\n>> {part.summary()}  -> bin '{target_bin}'")
        tried_yaws = []
        for attempt in range(1, config.MAX_ATTEMPTS_PER_PART + 1):
            grasps = [g for g in plan_grasps(self.arm, part, self.cell.q)
                      if all(abs(g.yaw - y) > 0.05 for y in tried_yaws)]
            if not grasps:
                print(f"   attempt {attempt}: no feasible grasp (tilt {math.degrees(part.tilt):.0f} deg) -> R2 nudge")
                key = (round(part.centre[0], 1), round(part.centre[1], 1))
                self.nudged[key] = self.nudged.get(key, 0) + 1
                if self.nudged[key] <= 2 and self.nudge(part):
                    return "nudged"            # next cycle re-scans and re-ranks the table
                break
            g = grasps[0]
            tried_yaws.append(g.yaw)
            print(f"   attempt {attempt}: {g.summary()}  ({len(grasps)} candidates)")

            # ---- ACT: approach, grasp
            self.cell.open()
            self.cell.follow(g.path_in)
            self.cell.close()
            # ---- V1: did the fingers stop on something?
            k = self.cell.knuckle()
            holding = k is None or k < config.GRIPPER_EMPTY_KNUCKLE
            self.cell.follow(g.path_out)
            # ---- V2: is the part gone from the table spot?
            still_there = self.refind(part, radius=0.03, quiet=True,
                                      max_z=config.TABLE_TOP_Z + config.LIFT_HEIGHT * 0.5)
            if not holding or still_there is not None:
                why = "fingers closed on nothing" if not holding else "part did not lift (slipped)"
                print(f"   V1/V2 FAIL: {why} -> R1 re-perceive + next candidate")
                self.stats["grasp_fail"] += 1
                self.cell.open()
                part = self.refind(part, radius=0.10)
                if part is None:
                    return "lost"
                continue

            # ---- place
            slot = self.bin_count[target_bin]
            place = plan_place(self.arm, target_bin, self.cell.q, g.yaw, slot)
            if place is None:
                print("   no IK to bin; dropping back in place")
                self.cell.open()
                self.stats["skipped"] += 1
                self.give_up.append(part.centre[:2].copy())
                return "place_unreachable"
            before = self.bin_volume(target_bin)
            self.cell.follow(place)
            self.cell.open()
            self.cell.follow([place[0]])
            # ---- V3: something new in the bin?
            after = self.bin_volume(target_bin)
            expected = float(np.prod(part.dims))
            ok = (after - before) > min(0.3 * expected, 15e-6)      # 15 cm3 cap for thin parts
            print(f"   V3 place check: {'OK' if ok else 'not seen in bin'} "
                  f"(bin volume +{(after - before) * 1e6:.0f} cm3, part ~{expected * 1e6:.0f} cm3)")
            self.bin_count[target_bin] += 1
            if attempt > 1:
                self.stats["recovered"] += 1
            self.stats["rejects" if target_bin == "reject" else "picked"] += 1
            return "placed" if ok else "placed_unverified"
        self.stats["skipped"] += 1
        self.give_up.append(part.centre[:2].copy())
        return "needs_human"

    def refind(self, part, radius, quiet=False, **kw):
        """Re-scan and return the detection closest to where `part` was."""
        best, best_d = None, radius
        for p in self.perceive(**kw):
            d = math.hypot(*(p.centre[:2] - part.centre[:2]))
            if d < best_d:
                best, best_d = p, d
        if best is not None and not quiet:
            print(f"   re-perceived: {best.summary()}")
        return best

    # ------------------------------------------------------------- main loop
    def run(self):
        self.go_home()
        t0 = time.time()
        for cycle in range(config.MAX_CYCLES):
            parts = [p for p in self.perceive()
                     if not any(same_spot(p.centre, g, 0.04) for g in self.give_up)]
            print(f"\n=== cycle {cycle + 1}: {len(parts)} part(s) on the table")
            for p in parts:
                print("   ", p.summary())
            if not parts:
                break
            part = parts[0]                              # topmost first (overlaps!)
            status = self.try_part(part)
            log_row({"time": time.strftime("%H:%M:%S"), "cycle": cycle + 1, "label": part.label,
                     "confidence": round(part.confidence, 2), "x": round(part.centre[0], 3),
                     "y": round(part.centre[1], 3), "yaw_deg": round(math.degrees(part.yaw), 1),
                     "tilt_deg": round(math.degrees(part.tilt), 1), "status": status})
            self.cell.move(config.HOME_Q)
        print("\n=== DONE in %.0fs:" % (time.time() - t0), self.stats)
        return self.stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["playground", "simulation"])
    ap.add_argument("--offline", action="store_true", help="free synthetic test, no Cyberwave")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    if not args.offline and not args.mode:
        ap.error("give --offline or --mode playground|simulation (mode is never left to the default)")

    arm = Arm()
    if args.offline:
        import synth
        cell = synth.FakeCell(arm, seed=args.seed)
        Controller(cell, arm, cell.depth).run()
        return

    import robot
    cw = robot.connect(args.mode)
    try:
        cell = robot.Cell(cw, args.mode)
        if args.mode == "simulation":
            Controller(cell, arm, cell.depth, cell.rgb).run()
        else:
            # Playground has no cameras and no contact physics: the REAL twin
            # executes every joint command, while a ghost copy of the scene
            # supplies the depth image and grasp feedback. Free to run.
            import synth
            mirror = synth.MirrorCell(cell, synth.FakeCell(arm, seed=0, scene="cyberwave", slip_first=False))
            Controller(mirror, arm, mirror.depth).run()
    finally:
        if args.mode == "simulation":
            robot.stop_simulation(cw)


if __name__ == "__main__":
    main()

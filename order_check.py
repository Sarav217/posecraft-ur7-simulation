"""
order_check.py - free offline test: pick all five parts in many different orders.

Uses the same joint targets and waits as the cloud workflows (pick_plans.json +
slotted_drops.json) and adds small random delays, like the cloud has. After each
sequence it checks where every part REALLY ended up, not just that the moves ran.

Run:  python order_check.py <mujoco_scene.xml> [how_many_orders] [seed]
  or: python order_check.py <mujoco_scene.xml> shaft,gear,bracket [seed]   (one exact order)
It also reports which step moved any other part. SLOTS_FILE env var = other drop spots.
"""
import itertools, json, os, random, sys
import numpy as np, mujoco
from pick_any import CHOICES, BINS, HOME, PARK

UR7P, GRIP = "7d7ab587d8cd46f7ba8d82c31146d60f__", "6665dad24128415c857bd76c0c32a56a__"
JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
          "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
BIN_HALF = 0.11                                    # bins are 22 x 22 cm

m = mujoco.MjModel.from_xml_path(sys.argv[1])
want = sys.argv[2] if len(sys.argv) > 2 else "6"
rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 1)
A = [m.actuator(UR7P + j + "_position").id for j in JOINTS]
GA = m.actuator(GRIP + "finger_motor").id
bid = {k: m.body(f"procedural__part_{k}__0").id for k in CHOICES}
plans = {k: v["joints"] for k, v in json.load(open("pick_plans.json"))["plans"].items()}
slots = json.load(open(os.environ.get("SLOTS_FILE", "slotted_drops.json")))["parts"]
print("timestep", m.opt.timestep, "noslip", m.opt.noslip_iterations)


def steps(a, b, count):
    a, b = np.array(a, float), np.array(b, float)
    return [a + (b - a) * i / count for i in range(1, count + 1)]


SOFT_CLOSE = json.loads(os.environ.get("SOFT", '{"shaft": [0.6, 0.7, 0.75]}'))
START_UP = {}
STRESS = bool(os.environ.get("STRESS"))            # STRESS=1: random position / grip errors
FRICTION = m.geom_friction.copy()
PART_GEOMS = {k: [g for g in range(m.ngeom) if m.geom_bodyid[g] == b] for k, b in bid.items()}


def tilt(d, k):
    """How far (deg) the part has tipped from the way it stood at the start."""
    up = d.xmat[bid[k]].reshape(3, 3) @ START_UP[k]
    return float(np.degrees(np.arccos(np.clip(up[2], -1, 1))))


def run(order):
    m.geom_friction[:] = FRICTION
    if STRESS:                                     # small random errors, like a real cell has
        for k in bid:
            m.geom_friction[PART_GEOMS[k]] = FRICTION[PART_GEOMS[k]] * rng.uniform(0.8, 1.1)
    d, bumps = mujoco.MjData(m), []
    if STRESS:
        for k in bid:
            a = m.joint(f"procedural__part_{k}__0_free").qposadr[0]
            d.qpos[a:a + 2] += [rng.uniform(-0.003, 0.003) for _ in range(2)]

    def wait(s):
        for _ in range(int((s + rng.uniform(0.02, 0.08)) / m.opt.timestep)):
            mujoco.mj_step(m, d)

    def go(targets, settle, name):
        before = {o: d.xpos[bid[o]].copy() for o in bid if o != k}
        for i, q in enumerate(targets):
            d.ctrl[A] = q
            wait(0.25 if i < len(targets) - 1 else settle)
        if os.environ.get("TRACE"):
            print(f"  {k:8s}{name:10s} at {np.round(d.xpos[bid[k]], 3)} tilt {tilt(d, k):.0f} deg", flush=True)
        for o, p0 in before.items():               # anything else that got bumped?
            if np.linalg.norm(d.xpos[bid[o]] - p0) > 0.008:
                bumps.append(f"{k} {name}: moved {o} to {np.round(d.xpos[bid[o]], 3).tolist()}")

    wait(1)
    for k in bid:                                  # which body axis points up at the start
        START_UP[k] = d.xmat[bid[k]].reshape(3, 3).T @ np.array([0, 0, 1.0])
    for k in order:
        p = plans[k]
        swing = slots[k]["swing"] if k in slots else steps(p["lift"], p["above_bin"], 6)
        lower = slots[k]["lower"] if k in slots else steps(p["above_bin"], p["drop"], 6)
        d.ctrl[GA] = 0.0; wait(1.5)
        go([HOME], 4, "home")
        go(steps(HOME, p["approach"], 4), 2, "approach")
        go(steps(p["approach"], p["pre_grasp"], 3), 2, "pre_grasp")
        go(steps(p["pre_grasp"], p["grasp"], 3), 3, "grasp")
        for grip in SOFT_CLOSE.get(k, []):         # nearly closed first, so it cannot flick the part
            d.ctrl[GA] = grip; wait(0.5)
        d.ctrl[GA] = 0.8; wait(2)
        go(steps(p["grasp"], p["lift"], 6), 3, "lift")
        go(swing, 4, "swing"); go(lower, 3, "lower")
        d.ctrl[GA] = 0.0; wait(1.5)
        if not os.environ.get("NO_RAISE"):         # straight up out of the bin first, so the
            go([lower[3], lower[1], swing[-1]], 1.5, "raise")   # fingers cannot sweep a neighbour
        go([HOME], 4, "go home"); go([PARK], 4, "park")
    bad = {}
    for k in order:                                # final check: every part on its own bin
        off = d.xpos[bid[k]][:2] - np.array(BINS[CHOICES[k]["bin"]])
        if np.max(np.abs(off)) > BIN_HALF or d.xpos[bid[k]][2] < 0.75 or tilt(d, k) > 20:
            bad[k] = np.round(d.xpos[bid[k]], 3).tolist() + [f"tilt {tilt(d, k):.0f}"]
    return bad, bumps


if want.isdigit():
    orders = list(itertools.permutations(CHOICES)); rng.shuffle(orders); orders = orders[:int(want)]
else:
    orders = [tuple(want.split(","))]
good = 0
for o in orders:
    bad, bumps = run(o); good += not bad
    print("\n    ".join([" > ".join(o) + " -> " + ("OK" if not bad else f"FAIL {bad}")] + bumps), flush=True)
print(f"{good}/{len(orders)} orders fully correct")

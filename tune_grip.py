"""
tune_grip.py - free offline stress test of one part's grip height and swing speed.

Each trial adds random errors (part up to 3 mm off, friction 0.8-1.1x, timing) and
reports whether the part ends upright on its own drop spot.
Run:  python tune_grip.py <mujoco_scene.xml> <part> <grip_z> <swing_steps> <trials> [seed]
      grip_z = 0 tests the moves that are in the plan files now.
"""
import sys
scene, part, gz, n, trials = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
seed = sys.argv[6] if len(sys.argv) > 6 else "1"
import os
os.environ["STRESS"] = "1"
sys.argv = ["order_check.py", scene, part, seed]
src = open("order_check.py").read()
exec(src[:src.index("if want.isdigit()")])          # reuse the same simulator
if gz:
    import grip_plan
    plans[part], swing, lower = grip_plan.plan(part, gz, n, float(os.environ.get("TURN", "0")))
    slots[part] = {"swing": swing, "lower": lower}
fails = []
for _ in range(trials):
    bad, bumps = run((part,))
    if bad or bumps:
        fails.append((bad, bumps))
print(f"{part:8s} grip {gz or 'now':>5} swing {n:2d} turn {os.environ.get("TURN", "0"):>4}: {trials - len(fails)}/{trials} ok", fails[:2] if fails else "", flush=True)

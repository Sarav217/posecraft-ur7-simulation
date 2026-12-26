"""
perception_check.py - free accuracy test of perception.py against ground truth.

Renders synthetic overhead depth for several random cluttered scenes
(synth.py: random yaw, a part stacked on another, a plate leaning at 55 deg),
runs detect_parts(), and matches every detection to the true part.
Reports position error, yaw error (mod 180 deg, boxes are symmetric),
tilt error and classification accuracy.
Run:  .venv\\Scripts\\python.exe perception_check.py
"""
import math

import numpy as np

import perception
import synth
from kinematics import Arm

arm = Arm()
rows = []
for seed in range(0, 8):
    cell = synth.FakeCell(arm, seed=seed, slip_first=False)
    dets = perception.detect_parts(cell.depth())
    for o in cell.objects:
        d = min(dets, key=lambda p: np.linalg.norm(p.centre[:2] - o["pos"][:2]), default=None)
        if d is None:
            continue
        pos_err = np.linalg.norm(d.centre[:2] - o["pos"][:2]) * 1000
        true_tilt = math.degrees(math.acos(min(1, abs(o["R"][2, 2]))))
        true_yaw = math.degrees(math.atan2(o["R"][1, 0], o["R"][0, 0]))
        yaw_err = abs((math.degrees(d.yaw) - true_yaw + 90) % 180 - 90)
        symmetric = o["kind"] == "cyl"
        rows.append((seed, o["name"], d.label, pos_err, None if symmetric else yaw_err,
                     abs(math.degrees(d.tilt) - true_tilt), true_tilt))
        print(f"seed {seed} {o['name']:15s} -> {d.label:15s} pos {pos_err:5.1f} mm  "
              f"[{d.dims[0]*1000:.0f},{d.dims[1]*1000:.0f},{d.dims[2]*1000:.0f}] yaw err {'  sym' if symmetric else f'{yaw_err:5.1f}'}  tilt {math.degrees(d.tilt):4.1f} (true {true_tilt:4.1f})")

ok = [r for r in rows if r[1] == r[2] or (r[1] == "unknown" and r[2] == "unknown")]
print(f"\nclassification: {len(ok)}/{len(rows)} correct")
print(f"position error: median {np.median([r[3] for r in rows]):.1f} mm, 90th pct {np.percentile([r[3] for r in rows], 90):.1f} mm")
ye = [r[4] for r in rows if r[4] is not None]
print(f"yaw error     : median {np.median(ye):.1f} deg, 90th pct {np.percentile(ye, 90):.1f} deg")
print(f"tilt error    : median {np.median([r[5] for r in rows]):.1f} deg (steep plates: "
      + ", ".join(f"{r[5]:.0f}" for r in rows if r[6] > 40) + ")")

# POSECRAFT: 6D-pose-based adaptive pick-and-place (Cyberwave simulation)

A closed-loop system: an overhead RGB-D camera finds randomly placed, rotated,
tilted and overlapping parts, estimates each part's **6D pose**, plans a grasp,
solves **inverse kinematics** with a collision check, picks the part, **verifies**
the result, and **recovers** when something goes wrong.

```
 PERCEIVE ──► 6D POSE ──► GRASP PLAN ──► IK + COLLISION ──► ACT
    ▲                                                        │
    └──── RECOVER ◄──── VERIFY (grasp / lift / place) ◄──────┘
```

## Cyberwave scene: `dheshs-workspace/envs/posecraft-workcell`
| Object | What |
|---|---|
| POSECRAFT Arm | Kinova Gen3 6-DoF + Robotiq 2F-85 + wrist RGB-D, on a 0.75 m pedestal at the origin |
| Overhead RGB-D Camera | Intel RealSense D455, 0.8 m above the table, looking down |
| Pick Table | 0.9 × 1.3 m, top at z = 0.75 m |
| 6 parts (dynamic) | L-bracket, gear blank, hex shaft, sensor housing, cover plate (leaning 20° on the housing), unknown purple object |
| 3 bins | metal (green), housing (blue), reject (red) |

## Files
| File | Role |
|---|---|
| `config.py` | every setting; IDs, geometry, part library, thresholds (API key is NOT here) |
| `kinematics.py` | URDF-based FK, damped-least-squares IK with joint limits, table-collision gate |
| `perception.py` | depth → point cloud → segmentation → layer split → 6D pose (PCA + plane fit) → classification |
| `grasp.py` | ranked grasp candidates (top-down or along the surface normal), IK-checked straight-line approach/lift, bin placement |
| `robot.py` | Cyberwave SDK I/O; mode always explicit, key from `CYBERWAVE_API_KEY` |
| `main.py` | the closed loop: verification (V1–V3) + recovery ladder (R1–R3), CSV log |
| `synth.py` | free offline stand-in: synthetic depth + kinematic twin + injected faults |
| `ik_check.py`, `perception_check.py` | free accuracy tests |

## Verification and recovery
* **V1 grasp**: the gripper knuckle stops before fully closing, so a part is between the fingers.
* **V2 lift**: a re-scan shows the part is gone from its spot (parts in the air are ignored).
* **V3 place**: the volume of material in the target bin grows by the part's size.
* **R1**: a miss or slip leads to a re-scan (the part may have moved) and the next-ranked grasp.
* **R2**: no feasible grasp (too steep, too wide, blocked) leads to a nudge with the closed gripper, then a re-scan.
* **R3**: after 3 attempts the part is flagged `needs_human` and the run continues.
* **Overlaps**: the topmost part is always picked first, so nothing is pulled from under another part.
* **Unknown or low-confidence parts** go to the reject bin.

## Run
```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe ik_check.py                 # free
.venv\Scripts\python.exe perception_check.py         # free
.venv\Scripts\python.exe main.py --offline --seed 3  # free, full loop on synthetic clutter
$env:CYBERWAVE_API_KEY = "<your key>"                # never written to a file
.venv\Scripts\python.exe main.py --mode playground   # free: real twin moves; ghost scene senses
.venv\Scripts\python.exe main.py --mode simulation   # MuJoCo + real RGB-D; costs credits, auto-stops
```

## Offline results (synthetic, `perception_check.py` / `main.py --offline`, 8 scenes)
* Pose: median position error 1.7 mm, median yaw error 1.5°, median tilt error 0.7°; a plate leaning at 55° is measured within 3°.
* Class: 41/48 on the first scan. Every unoccluded part is correct; the misses are the hidden part of a stacked pair.
* Closed loop: 34/48 parts placed with verification and 9 flagged `needs_human`. Every injected slip was detected; 17 failed grasps were recovered (R1).

These numbers test the **software logic**, not physics. `synth.py` has no contact
dynamics. The MuJoCo run is the real validation.

## Known limits (be honest in the demo)
* **Cyberwave cloud IK (Frax) did not converge** for this arm at any pose tried, so IK is solved locally from the URDF.
  The SDK's own pinocchio kinematics needs `pin`, which has no Windows wheel for Python 3.12.
* **Collision checking** covers arm links against the table (inflated capsules), not full meshes or part-to-arm contact.
* **Reach:** top-down grasps work 0.25–0.70 m from the arm base. Bins and parts were placed inside that ring.
* **Not yet verified against a real MuJoCo frame:** the overhead camera's optical-frame orientation (`OVERHEAD_CAM_R`),
  its depth FOV, the depth units returned by `get_frame("numpy")`, and whether the Robotiq knuckle joint reports a
  stalled angle when closed on a part (V1). Check these on the first simulation run.
* **Playground mode** has no cameras or contact physics. There the ghost scene supplies sensing, and the real twin only proves the motions.

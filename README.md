# POSECRAFT: Autonomous Robotic Picking and Sorting Using a UR7 Robot and 6D Pose Estimation

A simulated UR7 arm with a Robotiq 2F-85 gripper picks one of five parts from a table
and puts it in the correct coloured bin. An overhead depth camera (RealSense D455)
finds where each part is and how it is turned (its 6D pose).

New here? Read [POSECRAFT_simple_guide.pdf](POSECRAFT_simple_guide.pdf). It explains everything in easy English, with pictures.

| Part | Looks like | Bin |
|---|---|---|
| bracket | light grey block | green (metal) |
| gear | brown-grey round piece | green (metal) |
| shaft | tall yellow stick | green (metal) |
| housing | small blue box | blue (housing) |
| unknown | purple round stick | red (reject) |


https://github.com/user-attachments/assets/72fbef9c-9ff2-417a-904d-34d8d00c5ae9


## Try it on your computer (free, no account needed)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# pick parts in one exact order and check where each one really lands
.venv\Scripts\python.exe order_check.py scene/mujoco_scene.xml shaft,gear,bracket,housing,unknown

# 3 random orders; set STRESS=1 to add small position and grip errors
$env:STRESS = "1"
.venv\Scripts\python.exe order_check.py scene/mujoco_scene.xml 3
```

## Main files

| File | What it does |
|---|---|
| `scene/` | The simulation: MuJoCo scene and 3D models, exported from Cyberwave |
| `perception.py` | Depth picture -> parts with a 6D pose |
| `pick_any.py` | Names each part, then plans the grasp and the drop |
| `ur7_poses.py`, `kinematics.py` | Arm maths: where the joints must go |
| `pick_plans.json`, `slotted_drops.json` | The saved joint moves |
| `order_check.py` | Physics test of any pick order |
| `tune_grip.py`, `grip_plan.py` | Stress test for one part's grip height and swing speed |
| `build_selector_workflow.py`, `slotted_drops.py`, `raise_step.py`, `unknown_fix.py` | Make the Cyberwave workflow steps |
| `ops_*.json` | The workflow edits those scripts made |
| `pick_part.py` | Live run with the Cyberwave SDK: looks with the camera, then picks |
| `make_cinematic.py` | Renders the video (needs ffmpeg) |
| `make_guide.py` | Builds the PDF guide from `docs/guide_pictures` |

The other `*_diag.py` and `*_check.py` files are small tests from development.
`main.py`, `robot.py`, `grasp.py`, `synth.py` and `model/` belong to the first version, which used a
Kinova arm: see [docs/kinova_first_version.md](docs/kinova_first_version.md).

## Live run on Cyberwave (uses credits)

The API key is read only from the environment. Never write it in a file.

```powershell
$env:CYBERWAVE_API_KEY = "<your key>"
.venv\Scripts\python.exe pick_part.py --part gear --mode simulation
```

## Good to know

* The Pick workflows on the Cyberwave website use saved positions. They do not look again before each pick, so restart the simulation to reset the table.
* `pick_part.py` has the newest grip fixes but has not been run live with them yet.
* `posecraft_pick_any_cinematic.mp4` was made before those fixes, so its movements are slightly different.

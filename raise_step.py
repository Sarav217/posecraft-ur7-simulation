"""
raise_step.py - adds "Raise out of bin" to each part's branch of the workflow.

Why: after letting go, the arm used to jump straight home from low inside the
bin, and the open fingers swept the tall shaft out of it (see order_check.py).
Now it goes straight up first: back through lower steps 4 and 2 of 6, then to
the point above the bin.

Writes ops_raise.json: one insert_nodes operation per part, for
cw_edit_workflow_graph. The existing "Wait 1.5 s (part drops)" node that follows
becomes the pause at the top.   Run:  python raise_step.py
"""
import json
import numpy as np
from build_selector_workflow import arm, wait

plans = {k: v["joints"] for k, v in json.load(open("pick_plans.json"))["plans"].items()}
slots = json.load(open("slotted_drops.json"))["parts"]
ops = {}
for k, p in plans.items():
    above, drop = np.array(p["above_bin"]), np.array(p["drop"])
    lower = slots[k]["lower"] if k in slots else [above + (drop - above) * i / 6 for i in range(1, 7)]
    top = slots[k]["swing"][-1] if k in slots else above
    ops[k] = {"op": "insert_nodes", "after": f"{k}: Gripper open (release)",
              "rewire": "insert_before_downstream",
              "nodes": [wait(1.5, "fingers open"),
                        arm(f"{k}: Raise out of bin step 1/3", lower[3]), wait(0.25, "raise 1/3"),
                        arm(f"{k}: Raise out of bin step 2/3", lower[1]), wait(0.25, "raise 2/3"),
                        arm(f"{k}: Raise out of bin", top)]}
json.dump(ops, open("ops_raise.json", "w"), separators=(",", ":"))

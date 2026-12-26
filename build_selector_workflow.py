"""
build_selector_workflow.py - turn pick_plans.json into Cyberwave workflow graph edits.

The workflow ("POSECRAFT Pick Any Part") has a run parameter `part`
(dropdown: bracket / gear / shaft / housing / unknown). Layout:

    trigger -> gripper open -> home --+--> [part == bracket?] -> bracket pick chain
                                      +--> [part == gear?]    -> gear pick chain
                                      +--> ... one branch per part

Only the branch whose condition is true runs (checked with a free test run).
Each chain replays the joint targets planned from that part's 6D pose
(pick_any_check.py writes them) with the SAME step timing that passed the
offline physics test:  small 0.25 s steps on every move near the table or
while holding the part.

Writes ops_head.json and ops_<part>.json - each is the `operations` list for
one cw_edit_workflow_graph call.  No network here.
"""
import json

UR7 = "7d7ab587-d8cd-46f7-ba8d-82c31146d60f"
GRIPPER = "6665dad2-4128-415c-857b-d76c0c32a56a"
KNUCKLE = "robotiq_85_left_knuckle_joint"
STEP_S = 0.25

data = json.load(open("pick_plans.json"))
JOINTS = data["joints"]
HOME = [-1.8226, -1.57, 1.57, -1.57, -1.57, 0.0]

# (target name, number of steps, settle seconds, label) - same as run_pick()
MOVES = [("approach", 4, 2, "Approach (high above part)"),
         ("pre_grasp", 3, 2, "Pre-grasp (12 cm above part)"),
         ("grasp", 3, 3, "Lower fingers around part"),
         ("GRIP_CLOSE", 0, 2, "Gripper close"),
         ("lift", 6, 3, "Lift 15 cm"),
         ("above_bin", 6, 4, "Swing over bin"),
         ("drop", 6, 3, "Lower into bin"),
         ("GRIP_OPEN", 0, 1.5, "Gripper open (release)"),
         ("home", 1, 4, "Return home"),
         ("park", 1, 4, "Park arm out of camera view")]


def arm(name, q):
    return {"node_type": "send_joint_commands", "name": name,
            "parameters": {"positions": {j: round(float(v), 4) for j, v in zip(JOINTS, q)},
                           "twin_uuid": UR7}}


def grip(name, value):
    return {"node_type": "send_joint_commands", "name": name,
            "parameters": {"positions": {KNUCKLE: value}, "twin_uuid": GRIPPER}}


def wait(seconds, why):
    return {"node_type": "timer", "name": f"Wait {seconds} s ({why})", "parameters": {"duration": seconds}}


def chain(part, plan):
    nodes, cur = [], list(HOME)
    for key, steps, settle, label in MOVES:
        if key == "GRIP_CLOSE":
            nodes += [grip(f"{part}: {label}", 0.8), wait(settle, "fingers squeeze")]
            continue
        if key == "GRIP_OPEN":
            nodes += [grip(f"{part}: {label}", 0), wait(settle, "part drops")]
            continue
        q = plan[key]
        for i in range(1, steps + 1):
            step = [c + (t - c) * i / steps for c, t in zip(cur, q)]
            last = i == steps
            nodes.append(arm(f"{part}: {label}" if last else f"{part}: {label} step {i}/{steps}", step))
            nodes.append(wait(settle, label) if last else wait(STEP_S, f"step {i}/{steps}"))
        cur = list(q)
    bin_name = data["plans"][part]["bin"]
    nodes.append({"node_type": "send_alert", "name": f"Alert: {part} placed in {bin_name} bin",
                  "parameters": {"name": f"POSECRAFT: {part} placed in {bin_name} bin",
                                 "severity": "info", "force": True, "twin_uuid": UR7}})
    return nodes


if __name__ == "__main__":
    import sys
    old_nodes = sys.argv[1:]            # uuids of test nodes to remove
    head = [{"op": "delete_node", "node": u} for u in old_nodes]
    head.append({"op": "insert_nodes", "after": "cc8feaff-3502-455f-aded-51b889885e7a", "rewire": "none", "nodes": [
        grip("Gripper open", 0), wait(1.5, "gripper opens"),
        dict(arm("Home", HOME), ref="home"), dict(wait(4, "reach home"), ref="ready")]})
    for part in data["plans"]:
        head.append({"op": "insert_nodes", "after": "ready", "rewire": "none", "nodes": [{
            "node_type": "conditional", "name": f"Is part {part}?", "ref": f"is_{part}",
            "parameters": {"operator": "equal", "right_value": part},
            "input_mappings": {"left_value": {"mode": "expression", "expression": "{params.part}"}}}]})
    json.dump(head, open("ops_head.json", "w"))
    for part, info in data["plans"].items():
        nodes, ops, after = chain(part, info["joints"]), [], f"is_{part}"
        for k in range(0, len(nodes), 40):          # the API takes at most 50 nodes per insert
            chunk = nodes[k:k + 40]
            chunk[-1] = dict(chunk[-1], ref=f"{part}_part{k // 40}")
            ops.append({"op": "insert_nodes", "after": after, "rewire": "none", "nodes": chunk})
            after = chunk[-1]["ref"]
        json.dump(ops, open(f"ops_{part}.json", "w"), separators=(",", ":"))
        print(part, len(ops[0]["nodes"]), "nodes")

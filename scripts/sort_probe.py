"""Sorting probe: make the wrong bin genuinely occur, then measure it.

In the main evaluation the wrong-bin count is 0 in all 350 trials,
because the bin is read directly from the instruction and passed
unchanged to the controller, so the "sort" half of the task is never
actually tested. This probe runs the same 50 seeds (0 to 49) with the
scripted RGB-D policy twice:

  control: the bin from the instruction, as in the main evaluation.
  swapped: the bin is swapped (left becomes right and right becomes
    left) at the controller call. This is fault injection, and it is
    labelled as such: the object is physically carried to the wrong
    bin, so a wrong-bin placement genuinely occurs and the scorer must
    detect it.

If the scorer works, the swapped run shows wrong_bin on every trial
where the grasp succeeded, and sort accuracy falls to 0. That proves
the sort-accuracy metric responds to bin errors, and it gives a
measured sort accuracy for trials where a bin error genuinely occurs.

Usage:
    python scripts/sort_probe.py
    python scripts/sort_probe.py --out results/eval_sort_probe.json

Only the simulator and the scripted policy are used, so no torch is
needed.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from controller import run_trial, score_trial
from env import PickSortEnv
from perception import find_target


def run_one(env, seed, swap_bin):
    instruction = env.reset(seed)
    rgb, depth, seg = env.render()
    found = find_target(rgb, depth, env.unproject, instruction,
                        use_depth=True, seg=seg, robot_id=env.robot)
    if found is None:
        return {"seed": seed, "outcome": "grasp_miss", "attempts": 0,
                "recovered": False, "not_found": True}
    grasp = {"x": found["x"], "y": found["y"], "z": found["z"],
             "cz": found["cz"], "yaw": found["yaw"]}
    target = dict(instruction)
    for obj in env.objects:
        if obj["color"] == instruction["color"] and obj["shape"] == instruction["shape"]:
            target["body_id"] = obj["id"]
            break
    bin_name = instruction["bin"]
    if swap_bin:
        bin_name = "right" if bin_name == "left" else "left"
    steps0 = env.steps
    result = run_trial(env, grasp, bin_name, max_attempts=1, jitter_seed=seed)
    result["outcome"] = score_trial(env, result, target)
    result["time_s"] = (env.steps - steps0) / 240.0
    result["seed"] = seed
    result["not_found"] = False
    result["bin_used"] = bin_name
    result["bin_instructed"] = instruction["bin"]
    return result


def summarise(trials):
    n = len(trials)
    counts = {}
    for r in trials:
        counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
    placed = sum(1 for r in trials
                 if r["outcome"] in ("success", "wrong_object", "wrong_bin"))
    success = counts.get("success", 0)
    return {
        "n": n,
        "success_rate": success / n if n else 0.0,
        "sort_accuracy": success / placed if placed else 0.0,
        "placed": placed,
        "counts": counts,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--out", default="results/eval_sort_probe.json")
    args = ap.parse_args()

    env = PickSortEnv()
    print("control: bin as instructed (50 trials)", flush=True)
    control = [run_one(env, s, swap_bin=False) for s in range(args.seeds)]
    print("swapped: bin swapped at the controller, fault injection (50 trials)", flush=True)
    swapped = [run_one(env, s, swap_bin=True) for s in range(args.seeds)]
    env.close()
    cs, ss = summarise(control), summarise(swapped)
    print(f"  control: success {cs['success_rate']:.2f}, "
          f"sort accuracy {cs['sort_accuracy']:.2f}, counts {cs['counts']}")
    print(f"  swapped: success {ss['success_rate']:.2f}, "
          f"sort accuracy {ss['sort_accuracy']:.2f}, counts {ss['counts']}")
    out = {"control": control, "swapped": swapped,
           "control_summary": cs, "swapped_summary": ss}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2, default=str)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()

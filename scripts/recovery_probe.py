"""Recovery probe: test retry where it can actually help.

In the main evaluation almost every failure is a perception error, and
the retry re-runs the same perception, so a 0.0 recovery rate there
measures the retry design, not the idea of recovery. This probe creates
the case recovery is built for: perception is correct, but the grasp
pose is perturbed by a known small error just outside the 0.04 m grasp
tolerance. The retry adds a random pose jitter of at most 12 mm, so it
can only recover trials whose error is within jitter range of the
tolerance. Each offset is run on the same 50 seeds (0 to 49) twice:
once with no retry (control) and once with up to 3 attempts.

Usage:
    python scripts/recovery_probe.py --offsets 0.045 0.05 0.06
    python scripts/recovery_probe.py --offsets 0.05 --out results/eval_recovery_probe.json

Only the simulator and the scripted policy are used, so no torch is
needed. The offset is applied in +x, which is stated as a limitation:
recovery may differ for other directions.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from controller import run_trial, score_trial
from env import PickSortEnv
from perception import find_target


def target_body_id(env, instruction):
    for obj in env.objects:
        if obj["color"] == instruction["color"] and obj["shape"] == instruction["shape"]:
            return obj["id"]
    return None


def run_one(env, seed, offset, max_attempts):
    """One trial with a correct perception and a perturbed grasp pose."""
    instruction = env.reset(seed)
    rgb, depth, seg = env.render()
    found = find_target(rgb, depth, env.unproject, instruction,
                        use_depth=True, seg=seg, robot_id=env.robot)
    if found is None:
        return {"seed": seed, "outcome": "grasp_miss", "attempts": 0,
                "recovered": False, "not_found": True}
    grasp = {"x": found["x"] + offset, "y": found["y"], "z": found["z"],
             "cz": found["cz"], "yaw": found["yaw"]}
    target = dict(instruction)
    target["body_id"] = target_body_id(env, instruction)
    steps0 = env.steps
    result = run_trial(env, grasp, instruction["bin"],
                       max_attempts=max_attempts, jitter_seed=seed)
    result["outcome"] = score_trial(env, result, target)
    result["time_s"] = (env.steps - steps0) / 240.0
    result["seed"] = seed
    result["not_found"] = False
    return result


def summarise(trials):
    n = len(trials)
    counts = {}
    for r in trials:
        counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
    with_retry = [r for r in trials if r["attempts"] > 1]
    recovered = [r for r in with_retry if r["outcome"] == "success"]
    return {
        "n": n,
        "success_rate": counts.get("success", 0) / n if n else 0.0,
        "counts": counts,
        "trials_with_retry": len(with_retry),
        "recovered_trials": len(recovered),
        "recovery_rate": (len(recovered) / len(with_retry)) if with_retry else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offsets", type=float, nargs="+", default=[0.05])
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--out", default="results/eval_recovery_probe.json")
    args = ap.parse_args()

    env = PickSortEnv()
    all_out = {}
    for offset in args.offsets:
        key = f"offset_{offset:.3f}"
        print(f"offset {offset:.3f} m (control, no retry)", flush=True)
        control = [run_one(env, s, offset, 1) for s in range(args.seeds)]
        print(f"offset {offset:.3f} m (recovery, up to 3 attempts)", flush=True)
        recovery = [run_one(env, s, offset, 3) for s in range(args.seeds)]
        cs, rs = summarise(control), summarise(recovery)
        all_out[key] = {"offset_m": offset, "control": control,
                        "recovery": recovery, "control_summary": cs,
                        "recovery_summary": rs}
        print(f"  control: success {cs['success_rate']:.2f} "
              f"({cs['counts'].get('success', 0)}/{cs['n']}), "
              f"grasp miss {cs['counts'].get('grasp_miss', 0)}")
        print(f"  recovery: success {rs['success_rate']:.2f} "
              f"({rs['counts'].get('success', 0)}/{rs['n']}), "
              f"trials with retry {rs['trials_with_retry']}, "
              f"recovered {rs['recovered_trials']}, "
              f"recovery rate {rs['recovery_rate']}")
    env.close()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(all_out, fh, indent=2, default=str)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()

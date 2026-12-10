"""Ablation + generalisation evaluation for RoboPick.

Conditions (same 50 randomised trials, fixed seeds, same scenes):
  a: scripted, RGB only, no recovery (baseline)
  b: behaviour cloning, RGB-D, no recovery
  c: behaviour cloning, RGB-D, with recovery (max 3 attempts)
Control:
  d: scripted, RGB-D, no recovery (isolates depth from learning)
  e: scripted, RGB-D, with recovery (extra control)
Depth cues unbundled (one cue at a time, scripted, no recovery):
  dh: depth for height only (grasp z from object top)
  dc: depth for centre only (grasp x, y from depth-derived centre)
  dy: depth for yaw only (oriented grasp yaw from depth PCA)
Generalisation: 20 trials with unseen shapes (capsule, cone).
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bc_model import GraspNet
from env import PickSortEnv
from policies import bc_grasp, run_policy_trial, scripted_grasp

OUTCOMES = ("success", "wrong_object", "grasp_miss", "drop", "wrong_bin")


def run_condition(env, model, condition, seeds, generalisation=False):
    """Run one condition over a seed list. Returns per-trial results."""
    results = []
    for seed in seeds:
        instruction = env.reset(seed, generalisation=generalisation)
        if condition == "a":
            fn = lambda: scripted_grasp(env, instruction, use_depth=False)
            attempts = 1
        elif condition == "b":
            fn = lambda: bc_grasp(env, instruction, model)
            attempts = 1
        elif condition == "c":
            fn = lambda: bc_grasp(env, instruction, model)
            attempts = 3
        elif condition == "d":
            fn = lambda: scripted_grasp(env, instruction, use_depth=True)
            attempts = 1
        elif condition == "e":
            fn = lambda: scripted_grasp(env, instruction, use_depth=True)
            attempts = 3
        elif condition == "dh":
            fn = lambda: scripted_grasp(env, instruction, use_depth=False,
                                        depth_cues={"height"})
            attempts = 1
        elif condition == "dc":
            fn = lambda: scripted_grasp(env, instruction, use_depth=False,
                                        depth_cues={"centre"})
            attempts = 1
        elif condition == "dy":
            fn = lambda: scripted_grasp(env, instruction, use_depth=False,
                                        depth_cues={"yaw"})
            attempts = 1
        else:  # pragma: no cover
            raise ValueError(condition)
        r = run_policy_trial(env, instruction, fn, max_attempts=attempts,
                             seed=seed)
        r["seed"] = seed
        r["instruction"] = instruction
        results.append(r)
        print(f"  {condition} seed {seed}: {r['outcome']} "
              f"attempts={r['attempts']} recovered={r['recovered']}", flush=True)
    return results


def summarise(results):
    n = len(results)
    counts = {o: sum(1 for r in results if r["outcome"] == o) for o in OUTCOMES}
    placed = sum(1 for r in results
                 if r["outcome"] in ("success", "wrong_object", "wrong_bin"))
    success = counts["success"]
    sort_acc = success / placed if placed else 0.0
    times = [r["time_s"] for r in results]
    first_fail = [r for r in results if r["attempts"] >= 1 and r.get("recovered") is False
                  and r["outcome"] == "grasp_miss"]
    recovered = sum(1 for r in results if r["recovered"])
    had_failed_first = sum(1 for r in results
                           if r["attempts"] > 1 or r["recovered"])
    # recovery rate: trials where a first grasp failed but the trial later
    # succeeded (only meaningful for the recovery condition)
    recovery_rate = None
    failed_first = [r for r in results if r["attempts"] > 1]
    if failed_first:
        recovery_rate = sum(1 for r in failed_first if r["outcome"] == "success") / len(failed_first)
    return {
        "n": n,
        "success_rate": success / n,
        "sort_accuracy": sort_acc,
        "mean_time_s": float(np.mean(times)),
        "median_time_s": float(np.median(times)),
        "counts": counts,
        "recovered_trials": recovered,
        "trials_with_retry": len(failed_first),
        "recovery_rate": recovery_rate,
        "not_found": sum(1 for r in results if r.get("not_found")),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/bc_grasp.pt")
    ap.add_argument("--conditions", default="a,b,c,d")
    ap.add_argument("--out", default="results/eval.json")
    args = ap.parse_args()

    torch.set_num_threads(4)
    model = None
    if os.path.exists(args.model):
        model = GraspNet()
        model.load_state_dict(torch.load(args.model, map_location="cpu")["state"])
        model.eval()
        print(f"loaded BC model from {args.model}")
    else:
        print(f"WARNING: no BC model at {args.model}; b/c conditions will fail")

    env = PickSortEnv()
    seeds = list(range(50))
    gen_seeds = list(range(100, 120))
    all_results = {}
    t0 = time.time()
    for cond in args.conditions.split(","):
        cond = cond.strip()
        if cond in ("b", "c") and model is None:
            print(f"skipping {cond}: no model")
            continue
        print(f"condition {cond} (main, 50 trials)", flush=True)
        res = run_condition(env, model, cond, seeds)
        all_results[cond] = {"main": res, "summary": summarise(res)}
        print(f"  -> {cond}: success {all_results[cond]['summary']['success_rate']:.2f} "
              f"sort {all_results[cond]['summary']['sort_accuracy']:.2f}", flush=True)
        print(f"condition {cond} (generalisation, 20 trials)", flush=True)
        gres = run_condition(env, model, cond, gen_seeds, generalisation=True)
        all_results[cond]["generalisation"] = gres
        all_results[cond]["gen_summary"] = summarise(gres)
        print(f"  -> {cond} gen: success "
              f"{all_results[cond]['gen_summary']['success_rate']:.2f}", flush=True)
    env.close()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(all_results, fh, indent=2, default=str)
    print(f"total evaluation time: {(time.time() - t0) / 60:.1f} min")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()

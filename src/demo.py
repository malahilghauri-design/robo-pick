"""GUI demo for RoboPick: one scripted RGB-D trial with recovery, then
one behaviour-cloning trial. Run it and screen-record the window.

Usage: python src/demo.py [--seed N]
"""

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bc_model import GraspNet
from env import PickSortEnv
from policies import bc_grasp, run_policy_trial, scripted_grasp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--model", default="models/bc_grasp.pt")
    args = ap.parse_args()

    model = None
    if os.path.exists(args.model):
        model = GraspNet()
        model.load_state_dict(torch.load(args.model, map_location="cpu")["state"])
        model.eval()
        print(f"loaded BC model from {args.model}")

    env = PickSortEnv(gui=True)
    seed = args.seed

    print("=== scripted RGB-D with recovery ===")
    instr = env.reset(seed)
    print("instruction:", instr)
    r = run_policy_trial(env, instr,
                         lambda: scripted_grasp(env, instr, use_depth=True),
                         max_attempts=3, seed=seed)
    print("outcome:", r["outcome"], "attempts:", r["attempts"])
    time.sleep(2.0)

    if model is not None:
        print("=== behaviour cloning, RGB-D ===")
        instr = env.reset(seed + 1)
        print("instruction:", instr)
        r = run_policy_trial(env, instr,
                             lambda: bc_grasp(env, instr, model),
                             max_attempts=1, seed=seed + 1)
        print("outcome:", r["outcome"], "attempts:", r["attempts"])
        time.sleep(2.0)

    env.close()
    print("demo done")


if __name__ == "__main__":
    main()

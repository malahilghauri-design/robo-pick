"""Collect behaviour-cloning demonstrations from the scripted expert.

Each demo is (RGB-D image, instruction, expert grasp pixel + yaw).
The expert is the scripted RGB-D policy; no arm motion is run while
collecting, so collection is fast. Demos use seen shapes only.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from env import PickSortEnv
from perception import find_target
from policies import project_point


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--out", default="data/demos.npz")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    env = PickSortEnv()
    images, depths, instrs, targets = [], [], [], []
    kept = 0
    for i in range(args.n):
        seed = args.seed0 + i
        instruction = env.reset(seed, generalisation=False)
        rgb, depth, seg = env.render()
        found = find_target(rgb, depth, env.unproject, instruction,
                            use_depth=True, seg=seg, robot_id=env.robot)
        if found is None or found["fallback"]:
            continue  # expert could not identify the target: not a clean demo
        u, v = project_point(env, (found["x"], found["y"], found["z"]))
        if not (0 <= u < 128 and 0 <= v < 128):
            continue
        images.append(rgb)
        depths.append(depth)
        instrs.append(instruction)
        targets.append([u / 127.0, v / 127.0, found["yaw"] / (np.pi / 2)])
        kept += 1
        if kept % 100 == 0:
            print(f"kept {kept} demos", flush=True)
    env.close()
    np.savez_compressed(
        args.out,
        images=np.asarray(images, dtype=np.uint8),
        depths=np.asarray(depths, dtype=np.float32),
        instrs=np.array([json.dumps(x) for x in instrs]),
        targets=np.asarray(targets, dtype=np.float32),
    )
    print(f"saved {kept} demos to {args.out}")


if __name__ == "__main__":
    main()

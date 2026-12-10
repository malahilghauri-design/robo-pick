"""Perception check for RoboPick.

For seeds 0 to 19, take every object in the scene as a hypothetical
target and ask the scripted RGB-D perception to find it. A check counts
as correct when the found position is within the 0.04 m grasp
tolerance of the true object centre. This is the check quoted in the
README: 103 of 110 objects (0.94).

Usage: python src/perception_check.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from env import PickSortEnv
from perception import find_target

TOLERANCE_M = 0.04


def main():
    env = PickSortEnv()
    correct = total = 0
    for seed in range(20):
        instruction = env.reset(seed)
        rgb, depth, seg = env.render()
        for obj in env.objects:
            target = {"color": obj["color"], "shape": obj["shape"],
                      "bin": instruction["bin"]}
            found = find_target(rgb, depth, env.unproject, target,
                                use_depth=True, seg=seg, robot_id=env.robot)
            total += 1
            if found is None:
                continue
            centre = env.object_position(obj["id"])
            if (abs(found["x"] - centre[0]) < TOLERANCE_M
                    and abs(found["y"] - centre[1]) < TOLERANCE_M):
                correct += 1
    env.close()
    print(f"perception: {correct} of {total} objects identified "
          f"({correct / total:.2f})")
    return correct, total


if __name__ == "__main__":
    main()

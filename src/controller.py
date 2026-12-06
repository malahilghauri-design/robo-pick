"""Arm control for RoboPick: pick, verify, retry, place.

The controller moves the KUKA iiwa through waypoints with inverse
kinematics, attaches the nearest object with a proximity-triggered
constraint (the iiwa model has no gripper fingers), verifies that the
object is really held after the lift, and retries with an adjusted pose
when the grasp failed.
"""

import math

import numpy as np

from env import TABLE_TOP_Z

LIFT_HEIGHT = 0.16
APPROACH_HEIGHT = 0.10


def run_trial(env, grasp, target_bin, max_attempts=1, jitter_seed=0):
    """Execute one pick-and-sort trial.

    grasp: dict with x, y, z, yaw (grasp pose from perception or policy).
    target_bin: "left" or "right".
    max_attempts: grasp attempts allowed (1 = no recovery, 3 = recovery).
    Returns a result dict with the outcome and the failure category.
    """
    rng = np.random.default_rng(jitter_seed)
    bin_xy = env.bins[target_bin]
    result = {"attempts": 0, "grasped_id": None, "outcome": "grasp_miss",
              "time_s": 0.0, "recovered": False, "fallback": False}
    held = None
    attempts = 0
    gx, gy, gz, gyaw = grasp["x"], grasp["y"], grasp["z"], grasp["yaw"]
    while attempts < max_attempts:
        attempts += 1
        # small deterministic pose adjustment on retries
        jx = float(rng.uniform(-0.012, 0.012)) if attempts > 1 else 0.0
        jy = float(rng.uniform(-0.012, 0.012)) if attempts > 1 else 0.0
        jyaw = float(rng.uniform(-0.5, 0.5)) if attempts > 1 else 0.0
        ax, ay = gx + jx, gy + jy
        # 0. stage high above the table first, so the elbow cannot sweep
        #    objects off the table on its way to the target
        env.move_ee((0.0, -0.05, TABLE_TOP_Z + 0.33),
                    env.down_orientation(gyaw + jyaw), steps=80)
        env.move_ee((ax, ay, TABLE_TOP_Z + 0.30),
                    env.down_orientation(gyaw + jyaw), steps=80)
        # 1. move above the object
        env.move_ee((ax, ay, TABLE_TOP_Z + APPROACH_HEIGHT + 0.06),
                    env.down_orientation(gyaw + jyaw), steps=90)
        # 2. descend to just above the object top face: the flange must
        #    not push the object away, so it stops above the top
        env.move_ee((ax, ay, grasp["z"] + 0.03),
                    env.down_orientation(gyaw + jyaw), steps=70)
        # 3. close (attach) and lift
        held = env.try_grasp()
        env.move_ee((ax, ay, TABLE_TOP_Z + LIFT_HEIGHT),
                    env.down_orientation(gyaw + jyaw), steps=90)
        # 4. verify: is the object really travelling with the arm?
        if env.held_object() is not None:
            break
        if held is not None:
            env.release()
            held = None
    result["attempts"] = attempts
    result["grasped_id"] = held
    if held is None:
        result["outcome"] = "grasp_miss"
        return result
    if attempts > 1:
        result["recovered"] = True
    # 5. carry to the bin and release low, inside the bin walls, so the
    #    object cannot bounce out
    bx, by = bin_xy
    env.move_ee((bx, by, TABLE_TOP_Z + LIFT_HEIGHT),
                env.down_orientation(0.0), steps=110)
    env.move_ee((bx, by, TABLE_TOP_Z + 0.03),
                env.down_orientation(0.0), steps=60)
    env.release()
    env.step(60)
    # 6. retract straight up first, so the flange cannot knock the
    #    placed object out of the bin, then move home
    env.move_ee((bx, by, TABLE_TOP_Z + 0.22),
                env.down_orientation(0.0), steps=70)
    env.move_ee((0.0, -0.10, TABLE_TOP_Z + 0.22),
                env.down_orientation(0.0), steps=80)
    result["held_at_release"] = held
    return result


def score_trial(env, result, target):
    """Score a finished trial against ground truth from the simulator.

    target: {"color", "shape", "bin"} plus "body_id" of the true target.
    Returns outcome: one of success, wrong_object, wrong_bin, grasp_miss,
    drop. The outcome is decided from the real final object positions.
    """
    if result.get("grasped_id") is None:
        return "grasp_miss"
    held = result["grasped_id"]
    if held != target["body_id"]:
        # the wrong object was picked; wherever it ended up, it is wrong
        return "wrong_object"
    if env.object_in_bin(held, target["bin"]):
        return "success"
    other = "right" if target["bin"] == "left" else "left"
    if env.object_in_bin(held, other):
        return "wrong_bin"
    return "drop"

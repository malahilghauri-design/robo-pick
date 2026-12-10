"""Tests for RoboPick. All tests use the real simulator (headless)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

from bc_model import GraspNet, instruction_vector, preprocess
from controller import run_trial, score_trial
from env import PickSortEnv, TABLE_TOP_Z
from perception import classify_shape, colour_blobs, find_target
from report_stats import mcnemar, wilson


@pytest.fixture(scope="module")
def env():
    e = PickSortEnv()
    yield e
    e.close()


def test_reset_is_deterministic(env):
    a = env.reset(7)
    objs_a = [(o["color"], o["shape"]) for o in env.objects]
    b = env.reset(7)
    objs_b = [(o["color"], o["shape"]) for o in env.objects]
    assert a == b
    assert objs_a == objs_b


def test_reset_has_distractors(env):
    env.reset(3)
    colors = [o["color"] for o in env.objects]
    shapes = [o["shape"] for o in env.objects]
    t = env.target
    assert any(c == t["color"] and s != t["shape"]
               for c, s in zip(colors, shapes))
    assert any(s == t["shape"] and c != t["color"]
               for c, s in zip(colors, shapes))


def test_render_shapes(env):
    env.reset(0)
    rgb, depth, seg = env.render()
    assert rgb.shape == (128, 128, 3) and rgb.dtype == np.uint8
    assert depth.shape == (128, 128)
    assert depth.min() > 0.1 and depth.max() <= 3.0


def test_instruction_format(env):
    instr = env.reset(0)
    assert set(instr) == {"color", "shape", "bin"}
    assert instr["color"] in ("red", "blue", "green", "yellow")
    assert instr["shape"] in ("cube", "sphere", "cylinder")
    assert instr["bin"] in ("left", "right")


def test_colour_blobs_find_objects(env):
    env.reset(0)
    rgb, depth, seg = env.render()
    blobs = colour_blobs(rgb, exclude=(seg == env.robot))
    total = sum(len(v) for v in blobs.values())
    assert total >= 3  # at least most objects are segmented


def test_find_target_matches_true_object(env):
    env.reset(0)
    rgb, depth, seg = env.render()
    found = find_target(rgb, depth, env.unproject, env.target,
                        use_depth=True, seg=seg, robot_id=env.robot)
    assert found is not None
    true = [o for o in env.objects
            if o["color"] == env.target["color"]
            and o["shape"] == env.target["shape"]][0]
    centre = env.object_position(true["id"])
    assert abs(found["x"] - centre[0]) < 0.05
    assert abs(found["y"] - centre[1]) < 0.05


def test_shape_classifier_on_seen_shapes(env):
    # over 6 seeds, the classifier should be right more often than not
    correct = total = 0
    for seed in range(6):
        env.reset(seed)
        rgb, depth, seg = env.render()
        blobs = colour_blobs(rgb, exclude=(seg == env.robot))
        for color, bl in blobs.items():
            for b in bl:
                from perception import blob_features
                f = blob_features(b, depth, env.unproject)
                if f is None:
                    continue
                pred = classify_shape(b, f)
                c = f["centre"]
                best, bd = None, 1e9
                for o in env.objects:
                    oc = env.object_position(o["id"])
                    d = float(np.linalg.norm(oc - c))
                    if d < bd:
                        best, bd = o, d
                if bd < 0.05:
                    total += 1
                    correct += int(pred == best["shape"])
    assert total > 0
    assert correct / total >= 0.70


def test_ik_reaches_targets(env):
    env.reset(0)
    for target in [(0.2, 0.15, TABLE_TOP_Z + 0.15),
                   (-0.25, 0.25, TABLE_TOP_Z + 0.15),
                   (0.45, 0.16, TABLE_TOP_Z + 0.15)]:
        pos = env.move_ee(target, env.down_orientation(0.0), steps=150)
        assert np.linalg.norm(np.array(pos) - np.array(target)) < 0.02


def test_grasp_attach_and_release(env):
    env.reset(0)
    obj = env.objects[0]
    centre = env.object_position(obj["id"])
    # stage high first, as the controller does, so the elbow cannot
    # sweep the object off the table on the way in
    env.move_ee((0.0, -0.05, TABLE_TOP_Z + 0.33),
                env.down_orientation(0.0), steps=80)
    env.move_ee((centre[0], centre[1], TABLE_TOP_Z + 0.25),
                env.down_orientation(0.0), steps=100)
    env.move_ee((centre[0], centre[1], centre[2] + 0.06),
                env.down_orientation(0.0), steps=80)
    held = env.try_grasp()
    assert held == obj["id"]
    env.move_ee((centre[0], centre[1], TABLE_TOP_Z + 0.25),
                env.down_orientation(0.0), steps=80)
    assert env.held_object() == obj["id"]
    env.release()
    assert env.held_object() is None


def test_instruction_vector():
    v = instruction_vector({"color": "red", "shape": "cube", "bin": "left"})
    assert v.shape == (11,)
    assert v.sum() == 3.0
    assert v[0] == 1.0 and v[4] == 1.0 and v[9] == 1.0


def test_bc_model_forward():
    import torch
    model = GraspNet()
    img = torch.zeros(2, 4, 64, 64)
    ins = torch.zeros(2, 11)
    out = model(img, ins)
    assert out.shape == (2, 3)
    assert torch.isfinite(out).all()


def test_preprocess_shapes(env):
    env.reset(0)
    rgb, depth, _ = env.render()
    t = preprocess(rgb, depth)
    assert t.shape == (4, 64, 64)
    assert t[3].min() >= 0.0


def test_wilson_interval_known_values():
    # 44/50: the interval reported for condition (d) in the README
    lo, hi = wilson(44, 50)
    assert 0.75 < lo < 0.77
    assert 0.93 < hi < 0.95
    assert lo < 0.88 < hi
    # 0/50: lower bound is 0, upper bound is small
    lo, hi = wilson(0, 50)
    assert lo == 0.0
    assert hi < 0.08
    # 25/50: the interval contains 0.5 and is about 0.14 wide each side
    lo, hi = wilson(25, 50)
    assert lo < 0.5 < hi
    assert 0.35 < lo < 0.38 and 0.62 < hi < 0.65


def test_mcnemar_known_values():
    # 50 paired trials: 28 both succeed, 16 only d succeeds, 6 both fail.
    # That is the a vs d main-test pattern: a-only 0, d-only 16.
    a = [True] * 28 + [False] * 16 + [False] * 6
    d = [True] * 28 + [True] * 16 + [False] * 6
    r = mcnemar(a, d)
    assert r["a_only"] == 0 and r["b_only"] == 16
    assert r["n_discordant"] == 16
    assert r["chi2_p"] < 0.001
    assert r["exact_p"] < 0.001
    # no discordant pairs: no evidence either way
    r = mcnemar([True, False], [True, False])
    assert r["n_discordant"] == 0 and r["chi2_p"] == 1.0


def test_depth_cues_unbundled(env):
    # each single cue changes only its own part of the grasp pose
    env.reset(0)
    rgb, depth, seg = env.render()
    kw = dict(unproject=env.unproject, instruction=env.target,
              seg=seg, robot_id=env.robot)
    full = find_target(rgb, depth, use_depth=True, **kw)
    rgb_only = find_target(rgb, depth, use_depth=False, **kw)
    height = find_target(rgb, depth, use_depth=False,
                         depth_cues={"height"}, **kw)
    centre = find_target(rgb, depth, use_depth=False,
                         depth_cues={"centre"}, **kw)
    yaw = find_target(rgb, depth, use_depth=False,
                      depth_cues={"yaw"}, **kw)
    assert full is not None and rgb_only is not None
    # height only: grasp z is the object top, as in full depth
    assert abs(height["z"] - full["z"]) < 1e-6
    assert height["z"] > TABLE_TOP_Z + 0.03
    # centre only: grasp x, y are the depth centre, as in full depth
    assert abs(centre["x"] - full["x"]) < 1e-6
    assert abs(centre["y"] - full["y"]) < 1e-6
    # yaw only: grasp z stays on the table plane, as in RGB only
    assert abs(yaw["z"] - rgb_only["z"]) < 1e-6
    # RGB only: fixed height, yaw 0, and no depth cue at all
    assert rgb_only["z"] == TABLE_TOP_Z + 0.03
    assert rgb_only["yaw"] == 0.0


def test_swapped_bin_is_wrong_bin(env):
    env.reset(0)
    rgb, depth, seg = env.render()
    found = find_target(rgb, depth, env.unproject, env.target,
                        use_depth=True, seg=seg, robot_id=env.robot)
    assert found is not None
    grasp = {"x": found["x"], "y": found["y"], "z": found["z"],
             "cz": found["cz"], "yaw": found["yaw"]}
    target = dict(env.target)
    target["body_id"] = [o["id"] for o in env.objects
                         if o["color"] == env.target["color"]
                         and o["shape"] == env.target["shape"]][0]
    result = run_trial(env, grasp, env.target["bin"],
                       max_attempts=1, jitter_seed=0)
    assert score_trial(env, result, target) == "success"
    # same scene, same grasp, only the bin is swapped
    env.reset(0)
    other = "right" if env.target["bin"] == "left" else "left"
    result = run_trial(env, grasp, other, max_attempts=1, jitter_seed=0)
    assert score_trial(env, result, target) == "wrong_bin"


def test_recovery_recovers_small_pose_error(env):
    # perception is correct, but the grasp pose is 42 mm off in x, just
    # outside the 0.04 m grasp tolerance. With no retry every trial
    # misses; with up to 3 attempts the 12 mm jitter recovers some.
    # Seeds 3, 5 and 7 recover in the probe run, so at least 2 of the
    # first 10 seeds must recover here.
    recovered = 0
    for seed in range(10):
        env.reset(seed)
        rgb, depth, seg = env.render()
        found = find_target(rgb, depth, env.unproject, env.target,
                            use_depth=True, seg=seg, robot_id=env.robot)
        assert found is not None
        grasp = {"x": found["x"] + 0.042, "y": found["y"],
                 "z": found["z"], "cz": found["cz"], "yaw": found["yaw"]}
        target = dict(env.target)
        target["body_id"] = [o["id"] for o in env.objects
                             if o["color"] == env.target["color"]
                             and o["shape"] == env.target["shape"]][0]
        result = run_trial(env, grasp, env.target["bin"],
                           max_attempts=3, jitter_seed=seed)
        if result["attempts"] > 1 and score_trial(env, result, target) == "success":
            recovered += 1
    assert recovered >= 2

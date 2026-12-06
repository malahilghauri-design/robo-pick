"""Tests for RoboPick. All tests use the real simulator (headless)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from bc_model import GraspNet, instruction_vector, preprocess
from env import PickSortEnv, TABLE_TOP_Z
from perception import classify_shape, colour_blobs, find_target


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

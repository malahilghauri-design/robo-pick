"""Policies for RoboPick: scripted (RGB / RGB-D) and learned (BC, RGB-D).

Both policies produce the same output: a grasp dict {x, y, z, yaw}.
The controller is shared, so the ablation compares perception and
recovery, not different arm motions.
"""

import numpy as np
import torch

from bc_model import GraspNet, instruction_vector, preprocess, wrap_yaw
from controller import run_trial, score_trial
from env import CAM_FAR, CAM_HEIGHT, CAM_NEAR, CAM_WIDTH
from perception import find_target


def project_point(env, point):
    """World point (x, y, z) -> pixel (u, v) in the camera image."""
    view = np.asarray(env.view_matrix).reshape(4, 4).T
    proj = np.asarray(env.proj_matrix).reshape(4, 4).T
    clip = proj @ view @ np.array([point[0], point[1], point[2], 1.0])
    ndc = clip[:3] / clip[3]
    u = (ndc[0] + 1.0) / 2.0 * CAM_WIDTH
    v = (1.0 - ndc[1]) / 2.0 * CAM_HEIGHT
    return float(u), float(v)


def scripted_grasp(env, instruction, use_depth=True, depth_cues=None):
    """Analytic perception: colour segmentation + depth geometry.

    `depth_cues` names the depth cues to use, one of "centre",
    "height", "yaw". With None, `use_depth` decides: True means all
    three cues, False means none.
    """
    rgb, depth, seg = env.render()
    found = find_target(rgb, depth, env.unproject, instruction,
                        use_depth=use_depth, seg=seg, robot_id=env.robot,
                        depth_cues=depth_cues)
    if found is None:
        return None
    return {"x": found["x"], "y": found["y"], "z": found["z"],
            "cz": found["cz"], "yaw": found["yaw"], "detail": found}


def bc_grasp(env, instruction, model, device="cpu"):
    """Learned perception: CNN predicts the grasp pixel and yaw."""
    rgb, depth, _ = env.render()
    img = preprocess(rgb, depth).unsqueeze(0).to(device)
    ins = torch.from_numpy(instruction_vector(instruction)).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(img, ins)[0].cpu().numpy()
    u = float(np.clip(out[0], 0.0, 1.0)) * (CAM_WIDTH - 1)
    v = float(np.clip(out[1], 0.0, 1.0)) * (CAM_HEIGHT - 1)
    yaw = float(wrap_yaw(out[2] * np.pi / 2))
    # depth at the predicted pixel gives the grasp height
    ui, vi = int(round(u)), int(round(v))
    ui = min(max(ui, 0), CAM_WIDTH - 1)
    vi = min(max(vi, 0), CAM_HEIGHT - 1)
    d = float(depth[vi, ui])
    b = (CAM_FAR - CAM_FAR * CAM_NEAR / max(d, 1e-6)) / (CAM_FAR - CAM_NEAR)
    pt = env.unproject(ui, vi, b)
    # the unprojected point is on the object surface; the centre is about
    # one half-height below it for these small objects
    return {"x": float(pt[0]), "y": float(pt[1]), "z": float(pt[2]),
            "cz": float(pt[2]) - 0.03,
            "yaw": yaw, "detail": {"u": u, "v": v}}


def run_policy_trial(env, instruction, grasp_fn, max_attempts=1, seed=0):
    """Run one full trial with a grasp function. Returns the outcome dict."""
    import time
    target = dict(instruction)
    # the true target body id: the object whose colour+shape match
    target["body_id"] = None
    for obj in env.objects:
        if obj["color"] == instruction["color"] and obj["shape"] == instruction["shape"]:
            target["body_id"] = obj["id"]
            break
    t0 = time.time()
    steps0 = env.steps
    grasp = grasp_fn()
    if grasp is None:
        return {"outcome": "grasp_miss", "attempts": 0, "recovered": False,
                "time_s": (env.steps - steps0) / 240.0,
                "wall_s": time.time() - t0, "not_found": True,
                "grasped_id": None}
    result = run_trial(env, grasp, instruction["bin"],
                       max_attempts=max_attempts, jitter_seed=seed)
    outcome = score_trial(env, result, target)
    result["outcome"] = outcome
    # simulated time (physics steps at 240 Hz) is the reported metric;
    # wall-clock time is recorded separately for transparency
    result["time_s"] = (env.steps - steps0) / 240.0
    result["wall_s"] = time.time() - t0
    result["not_found"] = False
    return result

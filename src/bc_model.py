"""Behaviour-cloning vision policy for RoboPick.

A small CNN maps a 64x64 RGB-D image plus a one-hot instruction
(colour 4 + shape 5 + bin 2 = 11) to a grasp target in image space:
pixel (u, v) and gripper yaw. The controller turns the pixel into a
3D grasp pose with the depth channel, so the policy is RGB-D throughout.
Localisation uses a spatial-softmax heatmap head, which keeps a 16x16
spatial map instead of collapsing the image to a vector.
"""

import numpy as np
import torch
import torch.nn as nn

COLORS = ("red", "blue", "green", "yellow")
SHAPES = ("cube", "sphere", "cylinder", "capsule", "cone")
BINS = ("left", "right")
IMG = 64


def instruction_vector(instruction):
    """One-hot vector for an instruction dict."""
    vec = np.zeros(len(COLORS) + len(SHAPES) + len(BINS), dtype=np.float32)
    vec[COLORS.index(instruction["color"])] = 1.0
    vec[len(COLORS) + SHAPES.index(instruction["shape"])] = 1.0
    vec[len(COLORS) + len(SHAPES) + BINS.index(instruction["bin"])] = 1.0
    return vec


def preprocess(rgb, depth):
    """RGB-D (128x128) to a 4x64x64 float tensor (RGB in [0,1], depth in m)."""
    import torch.nn.functional as F
    img = np.concatenate([rgb.astype(np.float32) / 255.0,
                          depth.astype(np.float32)[..., None]], axis=-1)
    t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    t = F.interpolate(t, size=(IMG, IMG), mode="bilinear", align_corners=False)
    return t[0]


class GraspNet(nn.Module):
    """Spatial-softmax grasp network.

    The encoder keeps a 16x16 spatial map (not a 4x4 one collapsed by
    flattening), the one-hot instruction is tiled over the map, and a
    1-channel heatmap is turned into a grasp pixel by a spatial
    softmax (soft argmax). A separate pooled head predicts yaw.
    Flattening a 4x4 map, as in the first version, caps localisation
    at about one 32-pixel cell, which measured 27.8 px mean error,
    no better than predicting the workspace centre.
    """

    def __init__(self, heat_size=16):
        super().__init__()
        self.heat_size = heat_size
        self.conv = nn.Sequential(
            nn.Conv2d(4, 16, 5, stride=2, padding=2), nn.ReLU(),   # 32
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),  # 16
            nn.Conv2d(32, 32, 3, stride=1, padding=1), nn.ReLU(),  # 16
            nn.Conv2d(32, 32, 3, stride=1, padding=1), nn.ReLU(),  # 16
        )
        n_ins = len(COLORS) + len(SHAPES) + len(BINS)
        self.fuse = nn.Sequential(
            nn.Conv2d(32 + n_ins, 32, 3, stride=1, padding=1), nn.ReLU(),
            nn.Conv2d(32, 16, 3, stride=1, padding=1), nn.ReLU(),
        )
        self.heat = nn.Conv2d(16, 1, 1)
        self.yaw_head = nn.Sequential(
            nn.Linear(32 + n_ins, 64), nn.ReLU(),
            nn.Linear(64, 1), nn.Tanh(),  # yaw / (pi/2), in [-1, 1]
        )

    def heatmap(self, image, instruction):
        """Raw 16x16 grasp heatmap logits (before softmax)."""
        feats = self.conv(image)  # (B, 32, 16, 16)
        b, _, h, w = feats.shape
        ins = instruction.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h, w)
        fused = self.fuse(torch.cat([feats, ins], dim=1))  # (B, 16, 16, 16)
        return self.heat(fused).view(b, h, w)

    def forward(self, image, instruction):
        feats = self.conv(image)  # (B, 32, 16, 16)
        b, _, h, w = feats.shape
        ins = instruction.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h, w)
        logits = self.heat(self.fuse(torch.cat([feats, ins], dim=1))).view(b, -1)
        probs = torch.softmax(logits, dim=1).view(b, h, w)
        grid = (torch.arange(h, dtype=image.dtype, device=image.device)
                + 0.5) / h
        u = (probs.sum(dim=1) * grid).sum(dim=1)
        v = (probs.sum(dim=2) * grid).sum(dim=1)
        pooled = feats.mean(dim=(2, 3))
        yaw = self.yaw_head(torch.cat([pooled, instruction], dim=1))[:, 0]
        return torch.stack([u, v, yaw], dim=1)


def wrap_yaw(yaw):
    """Wrap a grasp yaw to [-pi/2, pi/2]: the gripper is symmetric."""
    return (yaw + np.pi / 2) % np.pi - np.pi / 2

"""Train the behaviour-cloning grasp network on the collected demos."""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bc_model import GraspNet, instruction_vector, preprocess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", default="data/demos.npz")
    ap.add_argument("--out", default="models/bc_grasp.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    torch.set_num_threads(4)
    data = np.load(args.demos, allow_pickle=False)
    images, depths = data["images"], data["depths"]
    instrs = [json.loads(s) for s in data["instrs"]]
    targets = torch.from_numpy(data["targets"])
    n = len(targets)
    print(f"demos: {n}")
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    val_n = max(20, n // 5)
    val_idx, train_idx = perm[:val_n], perm[val_n:]

    # preprocess once (64x64 RGB-D)
    imgs = torch.stack([preprocess(images[i], depths[i]) for i in range(n)])
    ins = torch.stack([torch.from_numpy(instruction_vector(x)) for x in instrs])

    model = GraspNet()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    # Gaussian target heatmaps (16x16, sigma 1 cell) for the heatmap loss.
    # Training the soft-argmax coordinates by MSE alone stalls: a flat
    # heatmap gives a near-centre output and a near-zero gradient, so the
    # network never breaks symmetry. A pixel-wise loss on the heatmap
    # gives a direct gradient to every cell and drives localisation.
    grid = torch.arange(16, dtype=torch.float32) + 0.5

    def heat_targets(uv):
        cu = uv[:, 0:1] * 16.0  # (B, 1) target column, cell units
        cv = uv[:, 1:2] * 16.0
        du = grid[None, None, :] - cu[:, :, None]  # (B, 1, 16)
        dv = grid[None, :, None] - cv[:, :, None]  # (B, 16, 1)
        g = torch.exp(-(du ** 2 + dv ** 2) / 2.0)
        return g / g.sum(dim=(1, 2), keepdim=True)

    train_hist, val_hist = [], []
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(len(train_idx))
        tot = 0.0
        for s in range(0, len(order), args.batch):
            b = train_idx[order[s:s + args.batch]]
            pred = model(imgs[b], ins[b])
            logits = model.heatmap(imgs[b], ins[b])
            heat = -(heat_targets(targets[b][:, :2])
                     * torch.log_softmax(logits.view(len(b), -1), dim=1)
                     .view(len(b), 16, 16)).sum(dim=(1, 2)).mean()
            loss = loss_fn(pred, targets[b]) + heat
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        train_loss = tot / len(train_idx)
        model.eval()
        with torch.no_grad():
            vpred = model(imgs[val_idx], ins[val_idx])
            val_loss = loss_fn(vpred, targets[val_idx]).item()
            # position error in pixels
            perr = torch.sqrt(((vpred[:, :2] - targets[val_idx][:, :2]) ** 2).sum(1))
            pix_err = float(perr.mean().item() * 127.0)
        train_hist.append(train_loss)
        val_hist.append(val_loss)
        print(f"epoch {epoch + 1:2d}: train {train_loss:.5f} val {val_loss:.5f} "
              f"val pixel err {pix_err:.2f}px", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"state": model.state_dict(), "train_hist": train_hist,
                "val_hist": val_hist, "n_demos": n, "val_pixel_err": pix_err},
               args.out)
    print(f"saved model to {args.out}; final val pixel error {pix_err:.2f}px")


if __name__ == "__main__":
    main()

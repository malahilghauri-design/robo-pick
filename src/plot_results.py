"""Figures for RoboPick, generated from results/eval.json (real numbers)."""

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = {
    "a": "a: scripted\nRGB, no recovery",
    "b": "b: BC\nRGB-D, no recovery",
    "c": "c: BC\nRGB-D + recovery",
    "d": "d: scripted\nRGB-D, no recovery",
    "e": "e: scripted\nRGB-D + recovery",
}
OUTCOMES = ("success", "wrong_object", "grasp_miss", "drop", "wrong_bin")
OUTCOME_LABELS = {"success": "success", "wrong_object": "wrong object",
                  "grasp_miss": "grasp miss", "drop": "drop",
                  "wrong_bin": "wrong bin"}
COLORS = {"success": "#2e7d32", "wrong_object": "#c62828",
          "grasp_miss": "#ef6c00", "drop": "#6a1b9a", "wrong_bin": "#1565c0"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="results/eval.json")
    ap.add_argument("--outdir", default="figures")
    args = ap.parse_args()
    with open(args.eval) as fh:
        data = json.load(fh)
    conds = [c for c in ("a", "b", "c", "d", "e") if c in data]
    os.makedirs(args.outdir, exist_ok=True)

    # 1. success rate + sort accuracy, main vs generalisation
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(len(conds))
    w = 0.35
    for ax, key, title in ((axes[0], "summary", "Main test (50 trials)"),
                           (axes[1], "gen_summary", "Unseen shapes (20 trials)")):
        succ = [data[c][key]["success_rate"] for c in conds]
        sort = [data[c][key]["sort_accuracy"] for c in conds]
        ax.bar(x - w / 2, succ, w, label="success rate", color="#2e7d32")
        ax.bar(x + w / 2, sort, w, label="sort accuracy", color="#1565c0")
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[c] for c in conds], fontsize=8)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("fraction")
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "success_vs_sort.png"), dpi=150)
    plt.close(fig)

    # 2. failure breakdown (stacked, main)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bottom = np.zeros(len(conds))
    for outcome in OUTCOMES:
        vals = np.array([data[c]["summary"]["counts"][outcome] / data[c]["summary"]["n"]
                         for c in conds])
        ax.bar([LABELS[c] for c in conds], vals, bottom=bottom,
               label=OUTCOME_LABELS[outcome], color=COLORS[outcome])
        bottom += vals
    ax.set_ylabel("fraction of trials")
    ax.set_title("Failure breakdown, main test (50 trials per condition)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "failure_breakdown.png"), dpi=150)
    plt.close(fig)

    # 3. time per trial (mean simulated seconds; the sim step count is
    #    fixed per motion, so times cluster by outcome, not by trial)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    means = [float(np.mean([r["time_s"] for r in data[c]["main"]])) for c in conds]
    medians = [float(np.median([r["time_s"] for r in data[c]["main"]])) for c in conds]
    x = np.arange(len(conds))
    w = 0.35
    ax.bar(x - w / 2, means, w, label="mean", color="#1565c0")
    ax.bar(x + w / 2, medians, w, label="median", color="#2e7d32")
    for i, (m, md) in enumerate(zip(means, medians)):
        ax.text(i - w / 2, m + 0.1, f"{m:.2f}", ha="center", fontsize=8)
        ax.text(i + w / 2, md + 0.1, f"{md:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[c] for c in conds], fontsize=8)
    ax.set_ylabel("simulated seconds per trial")
    ax.set_title("Time per trial, main test (simulated time at 240 Hz)")
    ax.set_ylim(0, max(means + medians) * 1.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "time_per_trial.png"), dpi=150)
    plt.close(fig)

    # 4. recovery (condition c only)
    if "c" in data:
        s = data["c"]["summary"]
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar(["trials needing\na retry", "of those,\nrecovered to success"],
               [s["trials_with_retry"],
                round((s["recovery_rate"] or 0) * s["trials_with_retry"])],
               color=["#ef6c00", "#2e7d32"])
        ax.set_ylabel("trials")
        ax.set_title("Recovery in condition c (BC RGB-D + recovery)")
        fig.tight_layout()
        fig.savefig(os.path.join(args.outdir, "recovery.png"), dpi=150)
        plt.close(fig)
    # 5. example camera frames with the detected object marked
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
    from env import PickSortEnv
    from perception import find_target
    env = PickSortEnv()
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    for ax, seed, gen, title in (
            (axes[0], 3, False, "Main trial, seed 3"),
            (axes[1], 103, True, "Unseen-shape trial, seed 103")):
        instr = env.reset(seed, generalisation=gen)
        rgb, depth, seg = env.render()
        found = find_target(rgb, depth, env.unproject, instr,
                            use_depth=True, seg=seg, robot_id=env.robot)
        ax.imshow(rgb)
        if found is not None:
            cu, cv = found["blob"]["centroid"]
            circ = plt.Circle((cu, cv), 10, color="red",
                              fill=False, linewidth=2)
            ax.add_patch(circ)
            ax.plot([cu], [cv], "ro", ms=4)
        ax.set_title(f"{title}\n{instr['color']} {instr['shape']} to the "
                     f"{instr['bin']} bin", fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "example_frames.png"), dpi=150)
    plt.close(fig)
    env.close()
    print("figures written to", args.outdir)


if __name__ == "__main__":
    main()

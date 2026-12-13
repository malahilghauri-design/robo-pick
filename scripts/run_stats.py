"""Headline statistics for RoboPick from committed per-trial results.

Simulation only. Reads results/eval.json, results/eval_depth_cues.json,
results/eval_recovery_probe.json and results/eval_sort_probe.json.
Writes results/headline_stats.json, results/headline.csv and
figures/condition_comparison.png. No simulation is rerun.
"""
import csv
import itertools
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CONDITIONS = {
    "a": ("B0", "scripted RGB only, no recovery"),
    "b": ("B1", "behaviour cloning RGB-D, no recovery"),
    "c": ("P1", "behaviour cloning RGB-D, with recovery"),
    "d": ("P2", "scripted RGB-D, no recovery"),
    "e": ("P3", "scripted RGB-D, with recovery"),
    "dh": ("P2a", "scripted RGB plus depth height cue only"),
    "dc": ("P2b", "scripted RGB plus depth centre cue only"),
    "dy": ("P2c", "scripted RGB plus depth yaw cue only"),
}


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    centre = p + z * z / (2.0 * n)
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return (centre - half) / denom, (centre + half) / denom


def mcnemar_exact(a, b):
    a_only = sum(1 for x, y in zip(a, b) if x and not y)
    b_only = sum(1 for x, y in zip(a, b) if y and not x)
    n = a_only + b_only
    if n == 0:
        p = 1.0
    else:
        k = min(a_only, b_only)
        tail = sum(math.comb(n, i) * 0.5 ** n for i in range(k + 1))
        p = min(1.0, 2.0 * tail)
    chi2 = (abs(a_only - b_only) - 1.0) ** 2 / n if n else 0.0
    return {"a_only": a_only, "b_only": b_only, "n_discordant": n,
            "chi2_continuity_corrected": chi2,
            "chi2_p": math.erfc(math.sqrt(chi2 / 2.0)) if n else 1.0,
            "exact_p": p}


def holm(pairs):
    """pairs: list of dicts with exact_p. Adds holm_p in place."""
    order = sorted(range(len(pairs)), key=lambda i: pairs[i]["exact_p"])
    m = len(pairs)
    running = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, (m - rank) * pairs[idx]["exact_p"])
        running = max(running, adj)
        pairs[idx]["holm_p"] = running
    return pairs


def summarise_trials(trials):
    n = len(trials)
    counts = Counter(t["outcome"] for t in trials)
    k = counts.get("success", 0)
    lo, hi = wilson(k, n)
    placed = sum(counts.get(x, 0) for x in
                 ["success", "wrong_object", "wrong_bin"])
    wall = [t["wall_s"] for t in trials if "wall_s" in t]
    sim = [t["time_s"] for t in trials if "time_s" in t]
    return {
        "n": n, "successes": k, "success_rate": k / n,
        "wilson_ci95": [lo, hi],
        "sort_accuracy": (k / placed) if placed else None,
        "placed": placed, "counts": dict(counts),
        "mean_sim_time_s": statistics.mean(sim) if sim else None,
        "median_sim_time_s": statistics.median(sim) if sim else None,
        "mean_wall_s_per_trial": statistics.mean(wall) if wall else None,
        "median_wall_s_per_trial": statistics.median(wall) if wall else None,
        "mean_attempts": statistics.mean([t.get("attempts", 1)
                                          for t in trials]),
        "trials_with_retry": sum(1 for t in trials
                                 if t.get("attempts", 1) > 1),
        "recovered_trials": sum(1 for t in trials if t.get("recovered")),
    }


def paired(data, cond_a, cond_b, split):
    a = {t["seed"]: t["outcome"] == "success" for t in data[cond_a][split]}
    b = {t["seed"]: t["outcome"] == "success" for t in data[cond_b][split]}
    seeds = sorted(set(a) & set(b))
    return [a[s] for s in seeds], [b[s] for s in seeds]


def main():
    eval_data = json.loads((ROOT / "results/eval.json").read_text())
    depth_data = json.loads(
        (ROOT / "results/eval_depth_cues.json").read_text())
    recovery = json.loads(
        (ROOT / "results/eval_recovery_probe.json").read_text())
    sort_probe = json.loads(
        (ROOT / "results/eval_sort_probe.json").read_text())
    merged = dict(eval_data)
    for cond in ["dh", "dc", "dy"]:
        merged[cond] = depth_data[cond]

    conditions = {}
    for cond, (label, desc) in CONDITIONS.items():
        conditions[cond] = {"label": label, "description": desc}
        for split in ["main", "generalisation"]:
            conditions[cond][split] = summarise_trials(merged[cond][split])

    pairwise = {}
    for split in ["main", "generalisation"]:
        rows = []
        for cond_a, cond_b in itertools.combinations(CONDITIONS, 2):
            a, b = paired(merged, cond_a, cond_b, split)
            row = {"pair": f"{cond_a}_vs_{cond_b}", "a": cond_a,
                   "b": cond_b, "n_paired": len(a)}
            row.update(mcnemar_exact(a, b))
            rows.append(row)
        pairwise[split] = holm(rows)

    failure_by_shape = {}
    for cond in ["a", "b", "d"]:
        failure_by_shape[cond] = {}
        for split in ["main", "generalisation"]:
            by_shape = defaultdict(list)
            by_colour = defaultdict(list)
            for t in merged[cond][split]:
                by_shape[t["instruction"]["shape"]].append(t)
                by_colour[t["instruction"]["color"]].append(t)
            failure_by_shape[cond][split] = {
                "by_shape": {k: summarise_trials(v)
                             for k, v in sorted(by_shape.items())},
                "by_colour": {k: summarise_trials(v)
                              for k, v in sorted(by_colour.items())},
            }

    recovery_stats = {}
    for name, entry in recovery.items():
        control = [t["outcome"] == "success" for t in entry["control"]]
        rec = [t["outcome"] == "success" for t in entry["recovery"]]
        recovery_stats[name] = {
            "offset_m": entry["offset_m"],
            "control": summarise_trials(entry["control"]),
            "recovery": summarise_trials(entry["recovery"]),
            "paired_mcnemar_control_vs_recovery":
                mcnemar_exact(control, rec),
        }
    holm_rows = [v["paired_mcnemar_control_vs_recovery"]
                 for v in recovery_stats.values()]
    holm(holm_rows)

    stats = {
        "scope": "Simulation only. Main split 50 paired seeds 0 to 49. "
                 "Generalisation split 20 paired seeds 100 to 119 with "
                 "unseen capsule and cone shapes. Depth cue conditions "
                 "reuse the same seeds. Statistics computed from committed "
                 "per-trial records, no simulation rerun in this script.",
        "conditions": conditions,
        "pairwise_mcnemar_holm": pairwise,
        "pairwise_family": "All 28 condition pairs per split, Holm "
                           "correction applied within each split family "
                           "to exact McNemar p values.",
        "failure_by_shape_and_colour": failure_by_shape,
        "recovery_probe": recovery_stats,
        "sort_probe": {
            "control": summarise_trials(sort_probe["control"]),
            "swapped_bin_fault_injection":
                summarise_trials(sort_probe["swapped"]),
        },
    }
    (ROOT / "results/headline_stats.json").write_text(
        json.dumps(stats, indent=2))

    with open(ROOT / "results/headline.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["condition", "label", "description", "split", "n",
                         "successes", "success_rate", "wilson_lo",
                         "wilson_hi", "sort_accuracy", "mean_sim_time_s",
                         "mean_wall_s_per_trial", "wrong_object",
                         "grasp_miss", "drop", "wrong_bin"])
        for cond, entry in conditions.items():
            for split in ["main", "generalisation"]:
                r = entry[split]
                writer.writerow([cond, entry["label"], entry["description"],
                                 split, r["n"], r["successes"],
                                 r["success_rate"], r["wilson_ci95"][0],
                                 r["wilson_ci95"][1], r["sort_accuracy"],
                                 r["mean_sim_time_s"],
                                 r["mean_wall_s_per_trial"],
                                 r["counts"].get("wrong_object", 0),
                                 r["counts"].get("grasp_miss", 0),
                                 r["counts"].get("drop", 0),
                                 r["counts"].get("wrong_bin", 0)])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conds = list(CONDITIONS)
    labels = [f"{CONDITIONS[c][0]} ({c})" for c in conds]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for split, marker, offset in [("main", "o", -0.18),
                                  ("generalisation", "s", 0.18)]:
        rates = [conditions[c][split]["success_rate"] for c in conds]
        los = [rates[i] - conditions[c][split]["wilson_ci95"][0]
               for i, c in enumerate(conds)]
        his = [conditions[c][split]["wilson_ci95"][1] - rates[i]
               for i, c in enumerate(conds)]
        x = [i + offset for i in range(len(conds))]
        axes[0].errorbar(x, rates, yerr=[los, his], fmt=marker, capsize=3,
                         label=f"{split} split")
    axes[0].set_xticks(range(len(conds)), labels, rotation=25, ha="right")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("success rate, Wilson 95 percent CI")
    axes[0].legend()
    # Wall time is only comparable inside one run file. Depth cue
    # conditions were recorded in a separate run, so the cost panel
    # shows conditions a to e from results/eval.json only.
    cost_conds = ["a", "b", "c", "d", "e"]
    cost_labels = [f"{CONDITIONS[c][0]} ({c})" for c in cost_conds]
    wall = [conditions[c]["main"]["mean_wall_s_per_trial"]
            for c in cost_conds]
    sim = [conditions[c]["main"]["mean_sim_time_s"] for c in cost_conds]
    x = range(len(cost_conds))
    axes[1].bar([i - 0.2 for i in x], wall, 0.4, label="mean wall s")
    axes[1].bar([i + 0.2 for i in x], sim, 0.4, label="mean simulated s")
    axes[1].set_xticks(list(x), cost_labels, rotation=25, ha="right")
    axes[1].set_ylabel("seconds per trial, main split")
    axes[1].legend()
    fig.suptitle("RoboPick condition comparison, simulation only")
    fig.tight_layout()
    fig.savefig(ROOT / "figures/condition_comparison.png", dpi=150)
    plt.close(fig)

    for cond in conds:
        r = conditions[cond]["main"]
        print(cond, CONDITIONS[cond][0], r["successes"], "/", r["n"],
              "rate %.3f" % r["success_rate"],
              "wall %.3f" % r["mean_wall_s_per_trial"])
    key = [r for r in pairwise["main"]
           if r["pair"] in ("a_vs_d", "b_vs_d", "a_vs_dh", "d_vs_dh",
                            "a_vs_dc", "d_vs_e")]
    print(json.dumps(key, indent=2))


if __name__ == "__main__":
    main()

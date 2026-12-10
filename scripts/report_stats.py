"""Confidence intervals and paired tests for RoboPick results.

Reads results/eval.json (and any extra eval files given with --extra),
computes Wilson 95 percent intervals for every success rate, and runs a
McNemar test on the paired outcomes of two conditions on the same seeds.

The design is paired: every condition runs on the same scenes, so the
right comparison of two conditions is the discordant pairs, not two
independent proportions.

Usage:
    python scripts/report_stats.py
    python scripts/report_stats.py --eval results/eval.json
    python scripts/report_stats.py --eval results/eval.json \
        --extra results/eval_depth_cues.json results/eval_recovery_probe.json

Only the standard library is used, so this runs without torch.
"""

import argparse
import json
import math
import os
import sys


def wilson(k, n, z=1.96):
    """Wilson score interval for k successes out of n trials."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    centre = p + z * z / (2.0 * n)
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return (centre - half) / denom, (centre + half) / denom


def _binom_pmf(k, n, p=0.5):
    return math.comb(n, k) * p ** k * (1.0 - p) ** (n - k)


def mcnemar(a_outcomes, b_outcomes):
    """McNemar test on two paired lists of boolean success values.

    Returns a dict with the discordant counts, the chi-square statistic
    (with continuity correction), its p-value, and the exact two-sided
    binomial p-value. The chi-square p-value uses the 1-df survival
    function, which is erfc(sqrt(stat / 2)).
    """
    if len(a_outcomes) != len(b_outcomes):
        raise ValueError("paired lists must have the same length")
    both_ok = sum(1 for a, b in zip(a_outcomes, b_outcomes) if a and b)
    both_fail = sum(1 for a, b in zip(a_outcomes, b_outcomes) if not a and not b)
    a_only = sum(1 for a, b in zip(a_outcomes, b_outcomes) if a and not b)
    b_only = sum(1 for a, b in zip(a_outcomes, b_outcomes) if not a and b)
    n_disc = a_only + b_only
    if n_disc == 0:
        return {"both_ok": both_ok, "both_fail": both_fail,
                "a_only": a_only, "b_only": b_only, "n_discordant": 0,
                "chi2": 0.0, "chi2_p": 1.0, "exact_p": 1.0}
    stat = (abs(a_only - b_only) - 1.0) ** 2 / n_disc
    chi2_p = math.erfc(math.sqrt(stat / 2.0))
    # exact two-sided binomial p: twice the smaller tail, capped at 1
    k = min(a_only, b_only)
    tail = sum(_binom_pmf(i, n_disc) for i in range(k + 1))
    exact_p = min(1.0, 2.0 * tail)
    return {"both_ok": both_ok, "both_fail": both_fail,
            "a_only": a_only, "b_only": b_only, "n_discordant": n_disc,
            "chi2": stat, "chi2_p": chi2_p, "exact_p": exact_p}


def summarise_file(path):
    with open(path) as fh:
        data = json.load(fh)
    out = {}
    for cond, entry in sorted(data.items()):
        for split in ("main", "generalisation"):
            key = "summary" if split == "main" else "gen_summary"
            if key not in entry:
                continue
            s = entry[key]
            n = s["n"]
            k = s["counts"]["success"]
            lo, hi = wilson(k, n)
            out[f"{cond}/{split}"] = {
                "condition": cond, "split": split, "n": n, "successes": k,
                "success_rate": k / n, "wilson_lo": lo, "wilson_hi": hi,
                "sort_accuracy": s["sort_accuracy"],
                "counts": s["counts"],
            }
    return data, out


def paired_success(data, cond_a, cond_b, split="main"):
    """Paired success lists for two conditions on the same seeds."""
    a = {r["seed"]: r["outcome"] == "success"
         for r in data[cond_a][split]}
    b = {r["seed"]: r["outcome"] == "success"
         for r in data[cond_b][split]}
    seeds = sorted(set(a) & set(b))
    return [a[s] for s in seeds], [b[s] for s in seeds], seeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="results/eval.json")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--out", default="results/stats.json")
    args = ap.parse_args()

    all_rows = {}
    for path in [args.eval] + args.extra:
        data, rows = summarise_file(path)
        all_rows.update(rows)
        print(f"== {path} ==")
        for key in sorted(rows):
            r = rows[key]
            print(f"  {key}: success {r['success_rate']:.2f} "
                  f"({r['successes']}/{r['n']}), "
                  f"95% Wilson CI [{r['wilson_lo']:.2f}, {r['wilson_hi']:.2f}], "
                  f"sort accuracy {r['sort_accuracy']:.2f}")
        if path == args.eval:
            main_data = data

    print("== McNemar paired tests (same seeds) ==")
    tests = {}
    for split in ("main", "generalisation"):
        for cond_a, cond_b in (("a", "d"), ("b", "d"), ("c", "e")):
            if cond_a not in main_data or cond_b not in main_data:
                continue
            a, b, seeds = paired_success(main_data, cond_a, cond_b, split)
            if not seeds:
                continue
            res = mcnemar(a, b)
            tests[f"{cond_a}_vs_{cond_b}/{split}"] = res
            print(f"  {cond_a} vs {cond_b} ({split}, n={len(seeds)}): "
                  f"discordant {cond_a}-only={res['a_only']}, "
                  f"{cond_b}-only={res['b_only']}, "
                  f"chi2={res['chi2']:.2f}, p={res['chi2_p']:.4f}, "
                  f"exact p={res['exact_p']:.4f}")

    # depth-cue file: paired tests of each single cue against RGB only (a)
    # and against full RGB-D (d), when that file is supplied
    for path in args.extra:
        with open(path) as fh:
            extra = json.load(fh)
        if "dh" in extra and "a" in extra and "d" in extra:
            print(f"== McNemar paired tests, depth cues ({path}) ==")
            for split in ("main", "generalisation"):
                for cue in ("dh", "dc", "dy"):
                    if cue not in extra:
                        continue
                    for base, label in (("a", "RGB only"), ("d", "full RGB-D")):
                        a, b, seeds = paired_success(extra, cue, base, split)
                        if not seeds:
                            continue
                        res = mcnemar(a, b)
                        tests[f"{cue}_vs_{base}/{split}"] = res
                        print(f"  {cue} vs {base} ({split}, n={len(seeds)}): "
                              f"discordant {cue}-only={res['a_only']}, "
                              f"{base}-only={res['b_only']}, "
                              f"chi2={res['chi2']:.2f}, p={res['chi2_p']:.4f}, "
                              f"exact p={res['exact_p']:.4f}")

    result = {"intervals": all_rows, "mcnemar": tests}
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()

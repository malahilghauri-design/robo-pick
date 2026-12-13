# Claims Ledger: RoboPick

Author: Malahil Ghauri. All results are simulation only. No claim is
made about a real robot. Every claim names its evidence file.

| Claim | Evidence | Status |
| --- | --- | --- |
| B0 scripted RGB success 0.56 (28 of 50), Wilson CI 0.42 to 0.69, main split | `results/eval.json`, `results/headline.csv` | Supported, simulation |
| P2 scripted RGB-D success 0.88 (44 of 50), Wilson CI 0.76 to 0.94, main split | `results/eval.json`, `results/headline.csv` | Supported, simulation |
| RGB-D beats RGB only on paired main seeds: 16 discordant pairs, all for RGB-D, chi2 14.06, chi2 p 0.0002, exact p 0.000031, Holm p 0.00055 across 28 pairs | `results/headline_stats.json` from `scripts/run_stats.py` | Supported, simulation |
| B1 behaviour cloning success 0.14 (7 of 50) and P1 with recovery 0.14 (7 of 50) | `results/eval.json` | Supported negative result |
| Recovery recovered 0 trials in the main evaluation | `results/eval.json`, `results/headline_stats.json` | Supported negative result |
| P3 scripted RGB-D with recovery equals P2 at 0.88 (44 of 50), 0 discordant pairs, exact p 1.0 | `results/headline_stats.json` | Supported, recovery adds nothing at this operating point |
| Depth height cue alone P2a reaches 0.90 (45 of 50), centre alone P2b 0.80 (40 of 50), yaw alone P2c 0.56 (28 of 50) | `results/eval_depth_cues.json`, `results/headline.csv` | Supported ablation, simulation |
| Height alone vs full RGB-D: 1 discordant pair, exact p 1.0, Holm p 1.0. Height carries the measured gain | `results/headline_stats.json` | Supported |
| Generalisation split: P2 0.85 (17 of 20), B0 0.50 (10 of 20), B1 0.10 (2 of 20) on unseen capsule and cone shapes | `results/eval.json`, `results/headline.csv` | Supported, simulation, small n |
| Generalisation RGB-D vs RGB exact p 0.016, Holm p 0.25 across 28 pairs, so the small split does not survive family correction | `results/headline_stats.json` | Supported, non-significant after correction, reported plainly |
| Failure mode: B0 main failures are 17 grasp miss, 3 drop, 2 wrong object. P2 main failures are 4 wrong object, 1 grasp miss, 1 drop | `results/headline.csv` | Supported |
| Failure by shape: P2 generalisation cone 0 of 3, capsule 4 of 4. Cone is the measured unseen shape failure | `results/headline_stats.json` | Supported at n 3 for cone |
| Sort probe fault injection: control success 0.88 (44 of 50), swapped bin success 0.00 (0 of 50), wrong bin 44 | `results/eval_sort_probe.json` | Supported scorer check, labelled fault injection |
| Recovery probe: 42 mm offset success rises 3 of 50 to 18 of 50 with retry, exact p 0.000061, Holm p 0.00018 across 3 offsets. 50 mm offset stays 0 of 50 | `results/eval_recovery_probe.json`, `results/headline_stats.json` | Supported, offset in +x only |
| Cost in the main run file: mean wall time per trial B0 0.120 s, B1 0.102 s, P1 0.241 s, P2 0.141 s, P3 0.145 s. Mean simulated time B0 2.86 s, P2 3.42 s | `results/headline_stats.json` | Supported for recorded run, wall time comparable inside `results/eval.json` only |
| Behaviour cloning validation grasp pixel error 16.51 px, about 0.117 m at the table plane, outside the 0.04 m grasp tolerance | README learned policy section, training record | Supported as reported training measurement |

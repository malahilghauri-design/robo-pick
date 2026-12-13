# RoboPick

Language-conditioned pick-and-sort in cluttered scenes, in simulation.

Repository: https://github.com/malahilghauri-design/robo-pick
Built by Malahil Ghauri: https://www.linkedin.com/in/malahilghauri-4b5812357

A KUKA iiwa arm with an overhead RGB-D camera sorts 4 to 6 objects on a
table into a left or a right bin, following a text instruction such as
"pick the red cube and place it in the left bin". Each trial places the
objects at randomised positions with occlusions, and every scene has at
least one same-colour different-shape distractor and one same-shape
different-colour distractor, so colour alone or shape alone cannot
identify the target.

Author: Malahil Ghauri, BS Artificial Intelligence, The Islamia
University of Bahawalpur. Status: measured simulation study. All
numbers are simulation only, with no real robot claim.

## Headline result

Best measured headline first, in simulation only: the scripted
RGB-D policy P2 succeeded in 0.88 of trials (44 of 50), against B0
scripted RGB at 0.56 (28 of 50) on the same 50 paired scenes: 16
discordant pairs, all for RGB-D, chi2 14.06, chi2 p 0.0002, exact
p 0.000031, Holm p 0.00055 across all 28 condition pairs. The
negative result stays up top: behaviour cloning failed and recovery
recovered nothing in the main evaluation. B1 behaviour cloning
succeeded in 0.14 of trials (7 of 50), P1 behaviour cloning with
recovery also 0.14 (7 of 50), and recovery recovered 0 trials.

Question: which perception and policy condition sorts the instructed
object reliably in clutter, which depth cue carries the gain, what
does recovery actually fix, and what does each condition cost in
simulated and wall time?

## Conditions

| Label | Original letter | Condition |
| --- | --- | --- |
| B0 | a | Scripted RGB only, no recovery |
| B1 | b | Behaviour cloning RGB-D, no recovery |
| P1 | c | Behaviour cloning RGB-D, with recovery |
| P2 | d | Scripted RGB-D, no recovery |
| P3 | e | Scripted RGB-D, with recovery |
| P2a | dh | Scripted RGB plus depth height cue only |
| P2b | dc | Scripted RGB plus depth centre cue only |
| P2c | dy | Scripted RGB plus depth yaw cue only |

| Condition | Main success, 50 paired seeds | Wilson 95 percent CI | Generalisation success, 20 paired seeds | Mean simulated time, main | Mean wall time, main run file |
| --- | --- | --- | --- | --- | --- |
| B0 scripted RGB | 0.56 (28/50) | 0.42 to 0.69 | 0.50 (10/20) | 2.86 s | 0.120 s |
| B1 behaviour cloning | 0.14 (7/50) | 0.07 to 0.26 | 0.10 (2/20) | 2.09 s | 0.102 s |
| P1 BC with recovery | 0.14 (7/50) | 0.07 to 0.26 | 0.10 (2/20) | 4.76 s | 0.241 s |
| P2 scripted RGB-D | 0.88 (44/50) | 0.76 to 0.94 | 0.85 (17/20) | 3.42 s | 0.141 s |
| P3 RGB-D with recovery | 0.88 (44/50) | 0.76 to 0.94 | 0.85 (17/20) | 3.49 s | 0.145 s |
| P2a height only | 0.90 (45/50) | 0.79 to 0.96 | 0.80 (16/20) | 3.42 s | separate run file |
| P2b centre only | 0.80 (40/50) | 0.67 to 0.89 | 0.75 (15/20) | 3.35 s | separate run file |
| P2c yaw only | 0.56 (28/50) | 0.42 to 0.69 | 0.50 (10/20) | 2.86 s | separate run file |

Height alone carries the depth gain. P2a height only at 45 of 50 is
not different from P2 full RGB-D at 44 of 50 (1 discordant pair,
exact p 1.0, Holm p 1.0), and yaw alone matches RGB only trial for
trial. On the 20 generalisation trials, RGB-D against RGB has exact
p 0.016 and Holm p 0.25 across 28 pairs, so that small split result
does not survive family correction and is reported as such.

![Condition comparison](figures/condition_comparison.png)

Failure analysis: B0 main failures were 17 grasp miss, 3 drop and 2
wrong object. P2 main failures were 4 wrong object, 1 grasp miss and
1 drop. By instructed shape on the generalisation split, P2 scored
capsule 4 of 4 and cone 0 of 3, so cone is the measured unseen shape
failure at that small count. Recovery fixed small pose errors in the
probe (42 mm offset: 3 of 50 without retry to 18 of 50 with retry)
and fixed nothing at 50 mm (0 of 50 both ways).

Evidence map: `docs/CLAIMS_LEDGER.md` lists every claim with its
evidence file. `REPRODUCIBILITY.md` gives exact scope, entry points,
statistics protocol and licences. `CITATION.cff` gives citation
metadata. Headline tables rebuild from `results/headline.csv` and
`results/headline_stats.json` through `scripts/run_stats.py`.

## Results

All numbers below are measured from real simulation runs. Nothing is
hand-written or mocked. The full per-trial results are in
`results/eval.json`.

### Ablation: 50 randomised trials, seeds 0 to 49, same scenes for every condition

| Condition | Success | 95% CI | Sort accuracy | Mean time | Median time |
| --- | --- | --- | --- | --- | --- |
| (a) scripted RGB only, no recovery | 0.56 (28/50) | 0.42 to 0.69 | 0.93 | 2.86 s | 3.46 s |
| (b) behaviour cloning RGB-D, no recovery | 0.14 (7/50) | 0.07 to 0.26 | 0.64 | 2.09 s | 1.71 s |
| (c) behaviour cloning RGB-D, with recovery | 0.14 (7/50) | 0.07 to 0.26 | 0.64 | 4.76 s | 5.12 s |
| (d) scripted RGB-D, no recovery (control) | 0.88 (44/50) | 0.76 to 0.94 | 0.92 | 3.42 s | 3.46 s |
| (e) scripted RGB-D, with recovery (extra control) | 0.88 (44/50) | 0.76 to 0.94 | 0.92 | 3.49 s | 3.46 s |

Times are simulated seconds at 240 Hz. Success means the correct object
ended in the correct bin. Sort accuracy is correct placements divided by
placements. Success rate is the headline metric: sort accuracy counts
only trials where an object was placed, so it is always higher than
success rate and flatters weak policies (BC scores 0.64 sort accuracy
while succeeding in only 0.14 of trials).

The intervals are Wilson 95 percent intervals, computed by
`python scripts/report_stats.py` from the per-trial records in
`results/eval.json`; the full intervals are in `results/stats.json`.
Every condition ran on the same 50 scenes, so the comparisons below are
paired McNemar tests on the same seeds. RGB-D beats RGB only by 16
trials (44 vs 28): 16 discordant pairs, all in favour of RGB-D,
chi2 = 14.06, p = 0.0002 (exact p < 0.001). BC RGB-D against scripted
RGB-D is 37 discordant pairs, all in favour of the scripted policy,
chi2 = 35.03, p < 0.0001. Recovery changes nothing in the main test:
conditions (c) and (e) match (b) and (d) trial for trial.

### Failure breakdown, main test (counts out of 50)

| Condition | Success | Wrong object | Grasp miss | Drop | Wrong bin |
| --- | --- | --- | --- | --- | --- |
| (a) scripted RGB | 28 | 2 | 17 | 3 | 0 |
| (b) BC RGB-D | 7 | 4 | 39 | 0 | 0 |
| (c) BC RGB-D + recovery | 7 | 4 | 39 | 0 | 0 |
| (d) scripted RGB-D | 44 | 4 | 1 | 1 | 0 |
| (e) scripted RGB-D + recovery | 44 | 4 | 1 | 1 | 0 |

### Generalisation: 20 trials with unseen shapes, seeds 100 to 119

The objects are capsule and cone, two shapes the scripted shape rules
and the BC network never saw during development.

| Condition | Success | 95% CI | Sort accuracy | Mean time |
| --- | --- | --- | --- | --- |
| (a) scripted RGB | 0.50 (10/20) | 0.30 to 0.70 | 0.77 | 2.85 s |
| (b) BC RGB-D | 0.10 (2/20) | 0.03 to 0.30 | 0.67 | 2.06 s |
| (c) BC RGB-D + recovery | 0.10 (2/20) | 0.03 to 0.30 | 0.67 | 4.79 s |
| (d) scripted RGB-D | 0.85 (17/20) | 0.64 to 0.95 | 0.85 | 3.46 s |
| (e) scripted RGB-D + recovery | 0.85 (17/20) | 0.64 to 0.95 | 0.85 | 3.46 s |

On unseen shapes RGB-D still beats RGB only (17 vs 10): 7 discordant
pairs, all in favour of RGB-D, chi2 = 5.14, p = 0.023 (exact p = 0.016).

Failure counts on the unseen shapes: (a) 3 wrong object, 7 grasp miss;
(b) and (c) 1 wrong object, 16 grasp miss, 1 drop; (d) and (e) 3 wrong
object, 0 grasp miss.

### Depth cues, unbundled: one cue at a time, same 50 seeds

Condition (d) adds three depth cues at once: object top height, object
centre, and oriented grasp yaw. The run below switches each cue on
alone (`python src/evaluate.py --conditions a,d,dh,dc,dy --out
results/eval_depth_cues.json`), so each cue's effect is measured
separately. The re-run reproduced conditions (a) and (d) exactly
(28/50 and 44/50).

| Condition | Main success | 95% CI | Gen success | 95% CI |
| --- | --- | --- | --- | --- |
| (a) RGB only | 0.56 (28/50) | 0.42 to 0.69 | 0.50 (10/20) | 0.30 to 0.70 |
| (dh) height only | 0.90 (45/50) | 0.79 to 0.96 | 0.80 (16/20) | 0.58 to 0.92 |
| (dc) centre only | 0.80 (40/50) | 0.67 to 0.89 | 0.75 (15/20) | 0.53 to 0.89 |
| (dy) yaw only | 0.56 (28/50) | 0.42 to 0.69 | 0.50 (10/20) | 0.30 to 0.70 |
| (d) full RGB-D | 0.88 (44/50) | 0.76 to 0.94 | 0.85 (17/20) | 0.64 to 0.95 |

Height alone carries the gain. Height only (45/50) is not different
from full RGB-D (44/50): 1 discordant pair, McNemar p = 1.0, and it
beats RGB only by 17 trials (p = 0.0001). Centre only recovers most of
the gain (40/50, p = 0.003 against RGB only) but is 4 trials short of
full RGB-D (p = 0.13, not significant). Yaw only gives nothing: its
outcomes are identical to RGB only on all 50 main trials and all 20
generalisation trials (0 discordant pairs, p = 1.0), which fits the
design, since most objects are not elongated enough for the PCA yaw to
matter. On the 20 generalisation trials neither single cue reaches
significance against RGB only (height p = 0.077, centre p = 0.074),
because 20 trials are too few to separate them.

### Sorting: the wrong bin, tested for real

Wrong bin was 0 in all 350 trials of the main evaluation, because the
bin is read directly from the instruction and passed unchanged to the
controller, so the sort half of the task was never actually tested.
The sort probe (`python scripts/sort_probe.py`,
`results/eval_sort_probe.json`) runs the same 50 seeds twice with the
scripted RGB-D policy: once with the instructed bin, and once with the
bin swapped at the controller (left becomes right and right becomes
left). The swap is fault injection, labelled as such: the object is
physically carried to the wrong bin, so a wrong-bin placement genuinely
occurs and the scorer must detect it.

| Run | Success | Sort accuracy | Wrong bin |
| --- | --- | --- | --- |
| Control, bin as instructed | 0.88 (44/50) | 0.92 | 0 |
| Swapped bin | 0.00 (0/50) | 0.00 | 44 |

In the swapped run every trial where the grasp succeeded (44 of 50)
was scored wrong_bin, and sort accuracy fell to 0.00. The other 6
trials were unchanged (4 wrong object, 1 drop, 1 grasp miss), as
expected, since the swap only affects where a grasped object is
placed. The metric responds to bin errors, and the control run
reproduced condition (d) exactly (44 success, 4 wrong object, 1 drop,
1 grasp miss).

### Recovery

Recovery recovered 0 trials in the whole main evaluation. In condition
(c), 39 of 50 main trials and 16 of 20 generalisation trials needed a
retry, and none of them succeeded after retrying, so the recovery rate
is 0.0. In condition (e), only 1 of 50 main trials needed a retry, and
it also failed. The retry adds a small random pose jitter of at most
12 mm and re-runs the same perception on the same scene, so it cannot
fix a perception error: the BC network's grasp pixel error is about
117 mm (see below), and re-predicting the same pixel returns the same
wrong answer.

That 0.0 measures the retry design, not the idea of recovery, so the
recovery probe (`python scripts/recovery_probe.py`,
`results/eval_recovery_probe.json`) tests recovery where it can help:
perception is correct, but the grasp pose is perturbed by a known
small error just outside the 0.04 m grasp tolerance. Each offset runs
on the same 50 seeds, once with no retry and once with up to 3
attempts. The offset is applied in +x, which is a limitation of the
probe.

| Pose error | No retry, success | With retry, success | Recovered / retried | Recovery rate |
| --- | --- | --- | --- | --- |
| 42 mm | 0.06 (3/50) | 0.36 (18/50) | 15 / 47 | 0.32 |
| 45 mm | 0.00 (0/50) | 0.20 (10/50) | 10 / 50 | 0.20 |
| 50 mm | 0.00 (0/50) | 0.00 (0/50) | 0 / 50 | 0.00 |

Recovery works when the error is a small pose error: at 42 mm it
recovers 15 of 47 retried trials, and at 45 mm it recovers 10 of 50.
At 50 mm it recovers none, because a 50 mm error needs a near-maximum
jitter in exactly the right direction, and the remaining error from
the perception centre and the arm motion is too large. The honest
conclusion is now two-sided: retry with pose jitter cannot fix
perception errors (recovery rate 0.0 in the main evaluation), but it
does fix small pose errors, with the recovery rate falling as the
error grows past the tolerance.

### The learned policy, honestly

The behaviour cloning policy is weak, and the numbers show it. Its
validation grasp-pixel error is 16.51 px on a 128 px image, which is
about 0.117 m at the table plane (1 px is 7.1 mm there), far outside the
0.04 m grasp tolerance. That is why 39 of 50 main trials end in a grasp
miss. The first version of the network flattened a 4x4 feature map into
an MLP and measured 27.82 px validation error, no better than predicting
the workspace centre (27.5 px). The final network uses a spatial
softmax heatmap head and 1,687 demos, which cut the error to 16.51 px,
but that is still not good enough to grasp reliably. The scripted RGB-D
policy is the main result of this project, and the BC result is reported
as a negative result: with 1,687 demos and a small CNN, behaviour
cloning does not learn reliable instruction grounding in clutter.

### What the ablation shows

Depth is the difference, and height is the cue that carries it. The
scripted RGB-only policy (a) succeeds in 0.56 of trials, mostly failing
with grasp misses (17 of 50), because it guesses the grasp height from
the table plane and uses no orientation. Adding the depth channel (d)
raises success to 0.88. Splitting the cues shows the gain comes almost
entirely from the object top height: height alone reaches 0.90, centre
alone 0.80, and yaw alone 0.56, the same as RGB only. On unseen shapes
the scripted RGB-D policy still succeeds in 0.85 of trials; its only
failures there are wrong-object picks (3 of 20), where the shape
classifier mistakes a capsule or cone for a cylinder or cube. The scripted perception identified the correct object
in 103 of 110 objects (0.94) in a separate perception check over 20 seeds
(`python src/perception_check.py`).

![Success rate and sort accuracy](figures/success_vs_sort.png)

![Failure breakdown](figures/failure_breakdown.png)

![Time per trial](figures/time_per_trial.png)

![Recovery in condition c](figures/recovery.png)

![Example camera frames](figures/example_frames.png)

The example frames show the camera view with the detected object
circled in red: a green cylinder in a main trial (seed 3) and a red
capsule in an unseen-shape trial (seed 103).

## Method

### Scene

PyBullet, 240 Hz, gravity -9.81 m/s2. KUKA iiwa, 7 joints, inverse
kinematics with a damped least squares solver. Fixed overhead RGB-D
camera, 128x128. Table 0.8 m x 0.5 m at z = 0.62 m. Bins are 0.15 m
trays at (-0.45, 0.16) and (0.45, 0.16). Objects are 4 to 6 per trial,
colours red, blue, green, yellow, shapes cube, sphere, cylinder
(seen) and capsule, cone (unseen), size 0.85x to 1.2x, mass 0.15 kg.

### Scripted perception

Colour segmentation in HSV finds the blobs, the robot's own pixels are
masked out, and the target is the blob whose colour and classified
shape match the instruction. Shape is classified from the depth
channel: a sphere curves away from a fitted plane, a cube has a flat
filled top, a cylinder is in between, and elongated blobs get a PCA
yaw. Condition (a) uses colour only, a fixed grasp height on the table
plane, and yaw 0. Condition (d) uses depth for the object top height
and centre, and the PCA yaw for an oriented grasp. The three depth
cues can be switched on one at a time with the `depth_cues` argument
of `find_target` (`{"height"}`, `{"centre"}`, or `{"yaw"}`); see the
depth-cue table in Results.

### Learned policy

Behaviour cloning from the scripted RGB-D expert. GraspNet is a small
CNN: a 4-channel 64x64 RGB-D image goes through convolutions to a 16x16
spatial map, the one-hot instruction is tiled over the map, and a
1-channel heatmap is converted to a grasp pixel by a spatial softmax.
A pooled head predicts the gripper yaw. Training uses 1,687 demos from
the scripted expert (433 from seeds 1000 to 1499 and 1,254 from seeds
2000 to 3399), 60 epochs, Adam, learning rate 1e-3, batch 32, MSE on the
normalised pixel and yaw plus a pixel-wise loss on the heatmap. Final
validation MSE is 0.00905 and validation pixel error is 16.51 px.
Training took about 17 minutes on CPU.

### Controller and recovery

The controller moves the arm through IK waypoints: stage high above
the table (so the elbow cannot sweep objects away), approach, descend
to just above the object top face, attach, lift, carry, release low
inside the bin, and retract straight up. Grasping is a
proximity-triggered fixed constraint, because the iiwa model has no
gripper fingers: the object attaches when the end effector is
horizontally within 0.04 m of the object centre and vertically within
0.06 m above its top. After the lift, the controller checks whether the
gripper really holds the object. On failure it retries with a small
random xy and yaw jitter, up to 3 attempts.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest tests/ -q
python src/collect_demos.py --n 500 --seed0 1000 --out data/demos.npz
python src/collect_demos.py --n 1400 --seed0 2000 --out data/demos2.npz
python src/merge_demos.py data/demos.npz data/demos2.npz --out data/demos_all.npz
python src/train_bc.py --demos data/demos_all.npz --epochs 60 --out models/bc_grasp.pt
python src/evaluate.py --conditions a,b,c,d,e --out results/eval.json
python src/evaluate.py --conditions a,d,dh,dc,dy --out results/eval_depth_cues.json
python scripts/report_stats.py --extra results/eval_depth_cues.json
python scripts/run_stats.py
python scripts/sort_probe.py
python scripts/recovery_probe.py --offsets 0.042 0.045 0.05
python src/plot_results.py --eval results/eval.json --outdir figures
python src/perception_check.py
```

The demo needs a display: `python src/demo.py` runs one scripted trial
with recovery and one BC trial in the PyBullet GUI. See
`demo-script.md` for the video plan.

Docker: `docker build -t robopick .` then
`docker run --rm robopick` runs the tests.

## Limitations

1. Results are SIMULATION ONLY. The sim-to-real gap is not measured, and
   no claim is made about real-robot performance.
2. Grasping is a proximity-triggered constraint, not contact-based fingers,
   so grasp physics (friction, finger closure, slip) is not modelled.
3. The BC policy imitates the scripted expert, so it cannot exceed the
   expert, and it was trained on 1,687 demos only.
4. The camera is fixed and overhead.
5. Object shapes are simple primitives; real clutter is harder.
6. The recovery mechanism as implemented cannot fix perception errors.
   It does fix small pose errors; see the recovery probe in Results.
7. In the main evaluation the wrong-bin count is 0 by construction,
   because the bin is read directly from the instruction. The sort
   probe in Results measures sorting with a genuinely wrong bin.
8. The recovery probe applies its pose error in +x only; recovery may
   differ for other directions.

## References

1. Coumans, E. and Bai, Y. PyBullet, a Python module for physics
   simulation for games, robotics and machine learning.
   http://pybullet.org
2. PyBullet documentation: https://docs.google.com/document/d/10sXEhzFRSnvFcl3XxNGhnD4N2SedqwdAvK3dsihxVUA
3. KUKA iiwa URDF, included with PyBullet (`kuka_iiwa/model.urdf`).
4. Levine, S., Finn, C., Darrell, T. and Abbeel, P. End-to-end training
   of deep visuomotor policies. Journal of Machine Learning Research 17,
   2016. (Spatial softmax for vision-based control.)
5. Florence, P., Manuelli, L. and Tedrake, R. Self-supervised
   correspondence in visuomotor policy learning. IEEE Robotics and
   Automation Letters, 2020. (Dense visual features for manipulation.)
6. PyBullet quickstart guide: https://pybullet.org/wordpress/index.php/forum/

## Citation

Cite this project with `CITATION.cff`.

## License

MIT. See `LICENSE`.

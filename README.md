# RoboPick

Language-conditioned pick-and-sort in cluttered scenes, in simulation.

A KUKA iiwa arm with an overhead RGB-D camera sorts 4 to 6 objects on a
table into a left or a right bin, following a text instruction such as
"pick the red cube and place it in the left bin". Each trial places the
objects at randomised positions with occlusions, and every scene has at
least one same-colour different-shape distractor and one same-shape
different-colour distractor, so colour alone or shape alone cannot
identify the target.

## Results

All numbers below are measured from real simulation runs. Nothing is
hand-written or mocked. The full per-trial results are in
`results/eval.json`.

### Ablation: 50 randomised trials, seeds 0 to 49, same scenes for every condition

| Condition | Success | Sort accuracy | Mean time | Median time |
| --- | --- | --- | --- | --- |
| (a) scripted RGB only, no recovery | 0.56 (28/50) | 0.93 | 2.86 s | 3.46 s |
| (b) behaviour cloning RGB-D, no recovery | 0.14 (7/50) | 0.64 | 2.09 s | 1.71 s |
| (c) behaviour cloning RGB-D, with recovery | 0.14 (7/50) | 0.64 | 4.76 s | 5.12 s |
| (d) scripted RGB-D, no recovery (control) | 0.88 (44/50) | 0.92 | 3.42 s | 3.46 s |
| (e) scripted RGB-D, with recovery (extra control) | 0.88 (44/50) | 0.92 | 3.49 s | 3.46 s |

Times are simulated seconds at 240 Hz. Success means the correct object
ended in the correct bin. Sort accuracy is correct placements divided by
placements.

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

| Condition | Success | Sort accuracy | Mean time |
| --- | --- | --- | --- |
| (a) scripted RGB | 0.50 (10/20) | 0.77 | 2.85 s |
| (b) BC RGB-D | 0.10 (2/20) | 0.67 | 2.06 s |
| (c) BC RGB-D + recovery | 0.10 (2/20) | 0.67 | 4.79 s |
| (d) scripted RGB-D | 0.85 (17/20) | 0.85 | 3.46 s |
| (e) scripted RGB-D + recovery | 0.85 (17/20) | 0.85 | 3.46 s |

Failure counts on the unseen shapes: (a) 3 wrong object, 7 grasp miss;
(b) and (c) 1 wrong object, 16 grasp miss, 1 drop; (d) and (e) 3 wrong
object, 0 grasp miss.

### Recovery

Recovery recovered 0 trials in the whole evaluation. In condition (c),
39 of 50 main trials and 16 of 20 generalisation trials needed a retry,
and none of them succeeded after retrying, so the recovery rate is 0.0.
In condition (e), only 1 of 50 main trials needed a retry, and it also
failed. The retry adds a small random pose jitter of at most 12 mm and
re-runs the same perception on the same scene, so it cannot fix a
perception error: the BC network's grasp pixel error is about 117 mm
(see below), and re-predicting the same pixel returns the same wrong
answer. Recovery only helps when the first failure is a small pose
error, and in this evaluation almost every failure was a perception
error, not a pose error.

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

Depth is the difference. The scripted RGB-only policy (a) succeeds in
0.56 of trials, mostly failing with grasp misses (17 of 50), because it
guesses the grasp height from the table plane and uses no orientation.
Adding the depth channel (d) raises success to 0.88: the depth gives
the real object top height and centre, and an oriented grasp yaw from
the shape. On unseen shapes the scripted RGB-D policy still succeeds in
0.85 of trials; its only failures there are wrong-object picks (3 of
20), where the shape classifier mistakes a capsule or cone for a
cylinder or cube. The scripted perception identified the correct object
in 97 of 110 scenes (0.88) in a separate perception check over 20 seeds.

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
and centre, and the PCA yaw for an oriented grasp.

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
python src/train_bc.py --demos data/demos.npz --out models/bc_grasp.pt
python src/evaluate.py --conditions a,b,c,d --out results/eval.json
python src/plot_results.py --eval results/eval.json --outdir figures
```

The demo needs a display: `python src/demo.py` runs one scripted trial
with recovery and one BC trial in the PyBullet GUI. See
`demo-script.md` for the video plan.

Docker: `docker build -t robopick .` then
`docker run --rm robopick` runs the tests.

## Limitations

Results are SIMULATION ONLY. The sim-to-real gap is not measured, and
no claim is made about real-robot performance. Grasping is a
proximity-triggered constraint, not contact-based fingers, so grasp
physics (friction, finger closure, slip) is not modelled. The BC policy
imitates the scripted expert, so it cannot exceed the expert, and it
was trained on 1,687 demos only. The camera is fixed and overhead.
Object shapes are simple primitives; real clutter is harder. The
recovery mechanism as implemented cannot fix perception errors.

## References

- Coumans, E. and Bai, Y. PyBullet, a Python module for physics
  simulation for games, robotics and machine learning.
  http://pybullet.org
- PyBullet documentation: https://docs.google.com/document/d/10sXEhzFRSnvFcl3XxNGhnD4N2SedqwdAvK3dsihxVUA
- KUKA iiwa URDF, included with PyBullet (`kuka_iiwa/model.urdf`).
- Levine, S., Finn, C., Darrell, T. and Abbeel, P. End-to-end training
  of deep visuomotor policies. Journal of Machine Learning Research 17,
  2016. (Spatial softmax for vision-based control.)
- Florence, P., Manuelli, L. and Tedrake, R. Self-supervised
  correspondence in visuomotor policy learning. IEEE Robotics and
  Automation Letters, 2020. (Dense visual features for manipulation.)
- PyBullet quickstart guide: https://pybullet.org/wordpress/index.php/forum/

## License

MIT. See `LICENSE`.

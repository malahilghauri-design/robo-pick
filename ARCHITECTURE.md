# RoboPick architecture

## System overview

RoboPick is a vision-based pick-and-sort system in the PyBullet simulator.
A KUKA iiwa arm with a fixed overhead RGB-D camera sorts 4 to 6 objects on
a table into a left or a right bin, following a text instruction such as
"pick the red cube and place it in the left bin". The arm has no gripper
model, so grasping is simulated with a proximity-triggered fixed
constraint: when the end effector is close above an object, the object is
attached to the flange, carried, and released in the bin.

```
instruction (text)
      |
      v
+-----------+      +-----------+
|  PyBullet | RGB-D| perception|  grasp (x, y, z, yaw)
|  env      +----->| colour +  +------------------>
|  KUKA iiwa|      | shape +   |  scripted expert
|  table    |      | depth     |  or BC network
+-----------+      +-----------+
      ^                    |
      |  joint commands    v
      |            +-----------+      +-----------+
      +------------+ controller|----->|  trial    |
                   | IK +      |      |  outcome  |
                   | recovery  |      |  JSON     |
                   +-----------+      +-----------+
```

## Modules

| File | Role |
| --- | --- |
| `src/env.py` | `PickSortEnv`: PyBullet scene, KUKA iiwa, table, bins, randomised objects, camera, grasp constraint, bin checks. |
| `src/perception.py` | Colour segmentation, connected components, shape classification from depth, RGB-D grasp estimation, pixel to table mapping. |
| `src/controller.py` | `run_trial`: IK waypoint motion, grasp, lift, carry, release, retry with jitter (up to 3 attempts), failure classification. |
| `src/policies.py` | Scripted RGB / RGB-D grasp policies, learned BC grasp policy, trial runner shared by all conditions. |
| `src/bc_model.py` | `GraspNet`: spatial-softmax heatmap CNN (16x16) that maps RGB-D plus the instruction to a grasp pixel and yaw. |
| `src/collect_demos.py` | Collects demonstrations from the scripted RGB-D expert. |
| `src/train_bc.py` | Trains the BC network on the demos. |
| `src/evaluate.py` | Runs the ablation (a/b/c) and the generalisation test on fixed seeds, writes `results/*.json`. |
| `src/plot_results.py` | Builds the figures in `results/figures/` from the JSON results. |

## Simulation details

- Physics: PyBullet, 240 Hz fixed step, gravity -9.81 m/s2.
- Arm: KUKA iiwa, 7 revolute joints, `calculateInverseKinematics` with a
  damped least squares solver, joint limits from the URDF. Position control
  moves the end effector through Cartesian waypoints.
- Camera: 128x128 RGB-D, fixed overhead view, near 0.1 m, far 3.0 m.
  The robot's own pixels are masked out of the segmentation.
- Table: 0.8 m x 0.5 m at z = 0.62 m. Bins: 0.15 m x 0.15 m trays at
  (-0.45, 0.16) and (0.45, 0.16), floor 0.628 m, walls 0.05 m high.
- Objects: 4 to 6 per trial, colours red/blue/green/yellow, shapes
  cube/sphere/cylinder (seen) and capsule/cone (unseen), size 0.85x to
  1.2x, mass 0.15 kg, placed with at least 0.10 m separation and at least
  one same-colour different-shape and one same-shape different-colour
  distractor, so colour alone or shape alone cannot identify the target.
- Grasp: the end effector descends to just above the object top face and
  `try_grasp` attaches the nearest object that is horizontally within
  0.04 m and vertically within 0.06 m above its top. The flange must not
  push the object: the arm stages high above the table before approaching,
  and retracts straight up out of the bin after release.
- Timing: "time per trial" is simulated time (physics steps x 1/240 s),
  not wall-clock time.

## Methods

### Scripted baseline (conditions a and d)

Colour segmentation (HSV) finds all blobs; the target is the blob whose
colour and classified shape match the instruction. Shape is classified
from the depth channel: a sphere curves away from a fitted plane, a cube
has a flat filled top, a cylinder is in between, and elongated blobs get
a PCA yaw. Condition (a) uses colour only and a fixed grasp height on the
table plane with yaw 0. Condition (d) uses the depth channel to get the
object top height and centre, and an oriented grasp yaw from the PCA of
the top region.

### Learned policy (conditions b and c)

Behaviour cloning from the scripted RGB-D expert. `GraspNet` is a small
CNN: a 4-channel 64x64 RGB-D input goes through convolutions to a 16x16
spatial map, the one-hot instruction is tiled over the map, and a
1-channel heatmap is converted to a grasp pixel by a spatial softmax
(soft argmax). A pooled head predicts the gripper yaw. Training uses
1,687 demos from the scripted expert, 40 epochs, Adam, MSE loss on the
normalised pixel and yaw. The depth channel turns the predicted pixel
into a 3D grasp pose, so the learned policy is RGB-D throughout.

The first version of the network flattened a 4x4 feature map into an MLP.
Its validation pixel error was 27.8 px, no better than predicting the
workspace centre (27.5 px), because a 4x4 map caps localisation at about
one 32-pixel cell. The heatmap version replaced it.

### Recovery (condition c)

After a grasp attempt, the controller checks whether the gripper holds
the target object. If not, it retries with a small random xy jitter
(up to 3 attempts) and re-checks after each attempt. A trial counts as
recovered when it succeeds after at least one failed attempt. The
recovery rate is recovered trials divided by trials that needed a retry.

## Evaluation

- Main trials: seeds 0 to 49 (50 trials), same seeds for every condition.
- Generalisation trials: seeds 100 to 119 (20 trials), objects drawn
  from capsule and cone, which the scripted shape rules and the BC
  network never saw during development.
- Outcomes: success (target object in the correct bin), wrong object,
  grasp miss (nothing held after all attempts), drop (object held then
  lost outside both bins), wrong bin, not found (perception found no
  matching object). Sort accuracy is correct placements divided by
  placements. Times are simulated seconds per trial.
- Figures are generated from the saved JSON results only, never from
  hand-written numbers.

## Limitations

- Simulation only. The sim-to-real gap is not measured; no claim is made
  about real-robot performance.
- Grasping is a proximity-triggered constraint, not contact-based fingers.
  Grasp physics (friction, finger closure, slip) is not modelled.
- The BC policy imitates the scripted expert, so it cannot exceed the
  expert's perception accuracy, and it was trained on 1,687 demos only.
- The camera is fixed and overhead; there is no active viewpoint change.
- Object shapes are simple primitives; real clutter is harder.

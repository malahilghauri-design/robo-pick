# Reproducibility: RoboPick

Author: Malahil Ghauri, BS Artificial Intelligence, The Islamia
University of Bahawalpur.

## Exact measured scope

- Simulation only: PyBullet, 240 Hz, KUKA iiwa arm, fixed overhead
  RGB-D camera at 128 by 128, table 0.8 m by 0.5 m, 4 to 6 objects
  per trial. Grasping is a proximity triggered constraint within
  0.04 m horizontally and 0.06 m vertically, not contact fingers.
- Main split: 50 paired trials, seeds 0 to 49, same scenes for every
  condition. Seen shapes cube, sphere, cylinder.
- Generalisation split: 20 paired trials, seeds 100 to 119, with
  unseen capsule and cone shapes in the scene mix.
- Conditions: B0 scripted RGB, B1 behaviour cloning RGB-D, P1
  behaviour cloning with recovery, P2 scripted RGB-D, P3 scripted
  RGB-D with recovery, P2a height cue only, P2b centre cue only, P2c
  yaw cue only. Original letters a to e and dh, dc, dy are kept in
  result files.
- Behaviour cloning: 1,687 demos from the scripted RGB-D expert, 433
  from seeds 1000 to 1499 and 1,254 from seeds 2000 to 3399, 60
  epochs, Adam, learning rate 1e-3, batch 32. Validation pixel error
  16.51 px.
- Sort probe: same 50 seeds, scripted RGB-D, bin swapped at the
  controller as labelled fault injection.
- Recovery probe: same 50 seeds at pose offsets 42, 45 and 50 mm in
  +x, control with no retry against up to 3 attempts.

## Entry points

| Step | Command | Output |
| --- | --- | --- |
| Install | `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu` then `pip install -r requirements.txt` | environment |
| Tests | `python -m pytest tests/ -q` | test report |
| Collect demos | `python src/collect_demos.py --n 500 --seed0 1000 --out data/demos.npz` and the seed 2000 batch in README | `data/demos*.npz` |
| Train BC | `python src/train_bc.py --demos data/demos_all.npz --epochs 60 --out models/bc_grasp.pt` | `models/bc_grasp.pt` |
| Main evaluation | `python src/evaluate.py --conditions a,b,c,d,e --out results/eval.json` | per trial records |
| Depth cue ablation | `python src/evaluate.py --conditions a,d,dh,dc,dy --out results/eval_depth_cues.json` | per trial records |
| Original statistics | `python scripts/report_stats.py --extra results/eval_depth_cues.json` | `results/stats.json` |
| Headline statistics | `python scripts/run_stats.py` | `results/headline_stats.json`, `results/headline.csv`, `figures/condition_comparison.png` |
| Sort probe | `python scripts/sort_probe.py` | `results/eval_sort_probe.json` |
| Recovery probe | `python scripts/recovery_probe.py --offsets 0.042 0.045 0.05` | `results/eval_recovery_probe.json` |
| Figures | `python src/plot_results.py --eval results/eval.json --outdir figures` | result figures |

## Statistics protocol

- Success rate intervals are Wilson 95 percent intervals.
- Condition comparisons are paired exact McNemar tests on the same
  seeds. `scripts/run_stats.py` runs all 28 condition pairs per split
  and applies Holm correction within each split family. The recovery
  probe family has 3 offset comparisons with Holm correction.
- Descriptive success rates and inferential paired tests are reported
  separately. Sort accuracy divides by placements and flatters weak
  policies, so success rate is the headline metric.
- Wall time per trial is comparable only inside one run file. Depth
  cue wall times were recorded in a separate run and are stored in
  `results/headline_stats.json` with that scope. The cost figure
  shows conditions a to e from `results/eval.json`.
- Simulated time is task time at 240 Hz. Wall time is compute time
  on the recorded run machine.

## Pins and artefacts

- `requirements.txt` pins numpy, pybullet, matplotlib, scikit-learn,
  scipy and pytest. Torch 2.15.0 CPU is installed from the PyTorch
  CPU index first, as stated in `requirements.txt`.
- Per trial outcomes, instructions, attempts, simulated time and wall
  time are committed in `results/eval*.json`, so every table and test
  rebuilds without rerunning the simulator.
- Demo arrays and the trained model are local artefacts under `data/`
  and `models/`. The `data/` folder is excluded by `.gitignore`.

## Licence

Code is MIT licensed, see `LICENSE`. PyBullet and the KUKA iiwa URDF
keep their own licences, cited in README references.

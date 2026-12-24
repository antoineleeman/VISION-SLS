# Reproducing the paper

Install the package first, with the `images` extra, as in the [README](../README.md#installation). The SDP benchmarks need a [MOSEK license](https://www.mosek.com/products/academic-licenses/) in `~/mosek/mosek.lic`.

The humanoid needs its compiled dynamics. The repository has the Linux version (`src/vision_sls/dyn/G1/G1_ddyn.so`). On macOS, build `G1_ddyn.dylib` once, with Pinocchio in an environment of its own:

```
conda create -n pinocchio -c conda-forge python=3.10 pinocchio casadi
conda activate pinocchio
cd src/vision_sls/dyn/G1
python generate_ddyn.py
clang -fno-global-isel -fPIC -shared G1_ddyn.c -o G1_ddyn.dylib
```

## Paper and revised settings

The solver changed after the paper. `expe/configs` has both settings for each experiment that they affect:

| Setting | `paper/*.yaml` | `revised/*.yaml`, the default |
| --- | --- | --- |
| `delayed_process_noise`: process noise of a step, in the tube and its cost | at the state that it leads to | at the state that it comes from |
| `delayed_noise`: sensor noise in the gradient of the tube cost | at the same step | one step before, as in the tube itself |
| `convex_tube_cost`: Hessian of the tube cost | as it is | without its negative curvature |
| `qp_solver` | OSQP | qpOASES, exact |
| `max_iterations`, `accept_unconverged` | 20, then uses the last plan | 100, then gives no plan |
| `H_reg_coef` of the 4D car | 4 | 1 |

The paper settings give the plans of the original code; they need `casadi<3.8`, whose OSQP it used. The TurtleBot keeps the settings of its hardware plan, and the humanoid keeps OSQP, 20 iterations and the last plan; neither depends on the tube cost, so they have one setting. The commands below use the revised solver unless you pass `--config`:

```
python -m vision_sls.experiments light-dark nonrobust --config expe/configs/paper/light-dark.yaml --output results/paper
```

Success and constraint-violation rates over the 15 starts of Table I:

| Light-dark | Published | Paper settings | Revised |
| --- | --- | --- | --- |
| Ours | 100% / 0% | 100% / 0% | 100% / 0% |
| CE | 90.13% / 9.87% | 90.13% / 9.87% | 90.13% / 9.87% |
| NR | 87.73% / 12.27% | 87.73% / 12.27% | 92.93% / 7.07% |

The rows of the 4D car and the quadrotor have not been rerun yet with the camera. With the revised solver all quadrotor plans converge, but for the 4D car only 11 of 15 starts do for ours, 15 for CE and 5 for NR: its averages would leave out the others.

**4D car: check the rendering first.** The car's perception network needs images like those it was trained on, above all when the car is under the roof, which is 97% opaque. Not every computer renders them the same way. `check_rendering.py` compares the measurement errors on images rendered here with those on the stored features of the original images, in about a minute. On an Apple M1:

| Median error, share within the planner's noise bound | Original images | Rendered on the M1 |
| --- | --- | --- |
| Car under the roof | 0.020, 100% | 0.372, 3% |
| Car in the open | 0.021, 97% | 0.045, 78% |

Rollouts through the camera on such a computer do not test the method: on the M1, those of the revised solver succeed in 55% (violation rate 45%) over the 11 starts with a plan. `replay_errors.py` runs the same plans and controller without rendering. The measurement error of a state is then that of the trained network on the original image of the nearest of 5000 calibration states:

```
cd expe/parking_lot
python check_rendering.py
python replay_errors.py --config ../configs/paper/parking-lot.yaml --vary index=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14 --jobs 2 --output ../../results/replay
```

| Ours, 50 rollouts per start | Success | Violation |
| --- | --- | --- |
| Published, through the camera | 98.53% | 1.6% |
| Replayed errors, paper settings, 15 starts | 100% | 0% |
| Replayed errors, revised solver, 11 starts with a plan | 100% | 0% |

The replay does not replace the camera: some plans turn further than the calibration headings (±135°) or pass just outside the calibrated positions, where the nearest error may be too small.

## Figures and tables

Each experiment has a folder in `expe`; run its scripts from there. A planner script (`main_*.py`) solves the planning problem and saves the plan in `data/`; a rollout script (`run_*.py`) simulates the closed loop from that plan and saves the rollouts next to it. Every script takes the variant: `ours` (default), `CE` (certainty equivalent) or `nonrobust` (NR in the paper), then the number of rollouts, `--index` for another start state and `--seed` for other disturbances. The parking lot and quadrotor rollouts render each camera image in PyBullet and pass it through DINOv2, which opens a window.

| Result | Experiment | Commands, from the folder | Time |
| --- | --- | --- | --- |
| Fig. 1 (a, b) | humanoid | `expe/humanoid`: `python main_G1_of.py`, `python run_G1.py`, `python plot_rollout.py` | hours |
| Fig. 1 (c–e) | TurtleBot | `expe/hardware`: `python turtlebot_plan.py`, then the robot, then `python plot_rollout.py` | seconds |
| Fig. 3 | light-dark | `expe/light-dark`: `python main_light_dark.py`, `python plot.py`, `python plot_scaling.py` | seconds |
| Fig. 4 | 4D car | `expe/parking_lot`: `python main_parking_lot.py` for each variant (`nonrobust` with the paper settings, see below), `python run_parking_lot_dino.py` for `ours` and `nonrobust`, `python plot.py` | minutes |
| Fig. 5 | quadrotor | `expe/quad_perception`: `python main_quad10d_perception.py` for each variant, `python run_quad_dino.py` for `ours` and `nonrobust`, `python plot_with_baselines.py` | minutes |
| Table I | all four | the sweeps below | hours |
| Sec. VIII-A | F1/10 car | `expe/f1tenth`: `python train_lidar.py` to train the network again, then the command below | minutes |
| Learned CBF baseline | 4D car | `expe/learned_cbf`: `python generate_cbf_data.py`, `python train_cbf.py`, then the sweep below | hours |
| Table II | 4D car | `expe/parking_lot`: `python train_error_bound.py`, `python verify_perception.py` | |

For example, Fig. 4:

```
cd expe/parking_lot
for variant in ours CE; do python main_parking_lot.py $variant; done
python main_parking_lot.py nonrobust --config ../configs/paper/parking-lot.yaml   # the revised solver finds no plan here
python run_parking_lot_dino.py ours 50
python run_parking_lot_dino.py nonrobust 50
python plot.py                                    # imgs/parking_lot_full.png
```

**Table I** averages 15 random initial states with 50 rollouts each. A sweep solves the plan of each start and variant, runs its rollouts and writes one row per run in `sweep.csv`:

```
SETTINGS=paper    # or revised
CONFIGS=$(git rev-parse --show-toplevel)/expe/configs/$SETTINGS
STARTS=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14
for experiment in light-dark parking-lot quadrotor; do
  python -m vision_sls.experiments.sweep --config $CONFIGS/$experiment.yaml --vary variant=ours,CE,nonrobust --vary index=$STARTS --output table1/$SETTINGS/$experiment
done
python -m vision_sls.experiments.sweep humanoid --vary variant=ours,CE,nonrobust --seed 0 --output table1/humanoid   # one start, from expe/humanoid
```

`--jobs 4` runs four settings at a time; keep one for the parking lot and the quadrotor, whose rollouts open a PyBullet window each. The success rate (SR) and constraint-violation rate (CVR) of each variant are the means of the columns `success_rate` and `violation_rate` over its rows:

```
python -c "import csv, sys, statistics as s; rows = list(csv.DictReader(open(sys.argv[1])))
for v in ('ours', 'CE', 'nonrobust'):
    r = [x for x in rows if x['variant'] == v and x['success_rate']]
    print(v, 'SR %.2f%%' % (100 * s.mean(float(x['success_rate']) for x in r)), 'CVR %.2f%%' % (100 * s.mean(float(x['violation_rate']) for x in r)))" table1/paper/parking-lot/sweep.csv
```

**F1/10 car (Sec. VIII-A).** The car drives 14 m along a hallway and measures with a LiDAR, 100 rollouts from random positions across the hallway:

```
python -m vision_sls.experiments --config expe/configs/f1tenth.yaml --output results/f1tenth
```

All rollouts are safe (constraint violation rate 0%), as in the paper. The 93% that the paper compares with is from the article of Yang et al.; their controller is not in this repository. Differences from the [original code](https://github.com/nexuszhan/VISION-SLS/tree/benchmark):

- **The network is trained again**, since the original weights are not in its repository, for the measurement matrix `C` of the original one. The plan assumes a constant noise bound of 0.5, which holds for 99.9% of the scans at states between those of the training.
- **The LiDAR is written anew**, since the original simulator is under the GPL. It gives the same distances.

**Learned CBF.** The baseline follows a nominal IPOPT trajectory and replaces the inputs after which a network, trained on images of the scene, sees the car too close to an obstacle. It observes the true state and may render the image of any state, which our controller cannot. The trained network is in the repository, so the first two commands are only needed to train it again:

```
python expe/learned_cbf/generate_cbf_data.py      # 100,000 images, 1.2 GB
python expe/learned_cbf/train_cbf.py              # expe/learned_cbf/checkpoints/distance.pt
python -m vision_sls.experiments.sweep --config expe/configs/cbf.yaml --vary index=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14 --output table1/cbf
python expe/learned_cbf/summarize.py table1/cbf
```

`summarize.py` prints the rates of each start by two definitions, next to those noted in the original code. The original code stops a run at the goal or at a collision, and only counts collisions as violations; the other experiments always simulate the full horizon, and count the limits of the states and the goal region as well.

| Learned CBF, 15 starts × 50 rollouts | Success | Violation |
|---|---|---|
| Paper | 65.47% | 27.93% |
| Here, definitions of the original code | 65.9% | 33.2% |
| Here, definitions of the other experiments | 65.7% | 45.1% |

This took about 75 minutes on an M1 with `--jobs 3`. The means are close to the paper's, but single starts are not: start 6 succeeds in 100% of the rollouts here and in 46% in the notes of the original code, start 8 in 34% and 90%. What differs from the [original code](https://github.com/nexuszhan/VISION-SLS/tree/benchmark):

- **New plans start at their first input: our guess.** The committed code skips that input, since the lines that applied it are commented out. With exact distances instead of the network, 10 rollouts per start succeed in 29% that way and in 77% with the first input. We chose the second because it comes closer to the paper, so the match of the means does not confirm it.
- **The network is trained again.** The original weights are not in its repository. Ours has a mean validation error of 4 cm.
- **The car is the 4D model of the paper.** The committed script is set to the three-state model of the F1/10 car.
- **The search for a safe input ends after 10 draws of 10 inputs**, not after 0.5 s, so that the results do not depend on the computer.

Notes on single results:

- **Fig. 3 (a, b).** `plot_scaling.py` plots the solve times and tube costs measured for horizons 20 to 60, written in the script. `measure_scaling.py --config ../configs/paper/light-dark.yaml` measures them again, with ours and with MOSEK (needs a licence), and `plot_scaling.py --measured data/scaling.json` plots the result. The tube costs of ours are those of the paper to every digit; solve times depend on the computer.
- **Fig. 1 (c–e), hardware.** `turtlebot_plan.py` solves the plan that ran on the robot (variant CE) into `data/turtlebot_CE_0.npz`. It needs `casadi<3.8`: the OSQP of later versions finds another plan. The runs on the TurtleBot 4 use the ROS 2 repository; `plot_rollout.py` plots the three runs in `visited_poses_DINO_*.npz`.
- **Fig. 1 (a, b), humanoid.** `run_G1.py` simulates with the model's measurements and saves a PyBullet video of the first rollout in `video_frames`.
- **Table II.** `train_error_bound.py` fits the bound to 250 calibration points; for the other columns, change `sample_num` in the script and the file name that `verify_perception.py` loads. The calibration data of the 4D car (`expe/parking_lot/data`) and the data of the TurtleBot (`expe/hardware/dataset`) are in this repository.
- **Not in this repository, nor in the original one:** the training images and training scripts of the car's and quadrotor's perception networks, the calibration data of the quadrotor, the camera frames of Fig. 1 (e), and the other 14 initial states of the humanoid. The trained networks and the fitted bounds of each experiment are included.
- **SDP benchmark of the 4D car.** `expe/parking_lot/run_benchmark_SDP.py` solves the parking lot with MOSEK in about 15 minutes.

**Options of the figures.** Every figure script has `--pdf` for a vector figure, and `--help` lists the rest: `--zoom`, `--letters` and `--nonrobust-rollout` for the 4D car, `--open-loop` for the quadrotor, `--states` and `--all` for the humanoid, `--number-runs` and `--title` for the TurtleBot.

**Options of the training.** `expe/hardware/config/learn_model.yaml` sets the layers and activations, the weights of the loss, the decay of the learning rate, a start from trained weights, and logging to Weights & Biases (off by default: it sends the settings and losses to its server).

Each plan and each set of rollouts comes with a record of the same name, such as `data/unicycle_of_perception_0.json`. `--config <record>` repeats a run. If the solver doesn't converge, the plan isn't saved and the record ends in `.failed.json`.

## If your numbers differ

The record has what went into a run: the settings and seed, the task (start, goal, obstacles, time step, horizon, integrator, delay of the measurement), the definition of success and violation, the commit and the files changed since, the package versions, the computer, and the hashes of the plan and the network weights. The `.npz` next to it has what came out, with the noise of every rollout and whether each succeeded. Compare yours with ours:

```
python -m vision_sls.experiments.compare mine/data/rollout_0.json theirs/data/rollout_0.json
```

It lists every difference in what went in, then the rates with their 95% intervals: with 50 rollouts, a measured 96% may be anything from 87% to 99%. If the noise is the same, it also compares the rollouts one by one, and tells at which step the first ones part. Look at the differences in that order: other settings, another definition of success, another plan, and only then versions and the computer.

**Comparing controllers.** The noise depends only on the seed, the start and the disturbance, and is drawn before the simulation. So all controllers and variants meet the same noise, and `compare` on two of them counts the rollouts that only one of them solves, which tells more than two rates. Only the humanoid starts at the first state of its plan, which differs between plans by up to the solver's tolerance; `compare` then says that the starts differ.

**What the seed does not fix.** Another computer, version or number of threads rounds differently. The plans in `tests` agree up to the solver's tolerance on macOS and Linux. The PyBullet images depend on the graphics driver, and DINOv2 on the device (its code and weights are fixed), so expect small differences in the rollouts with images.



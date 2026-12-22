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

## Figures and tables

Each experiment has a folder in `expe`; run its scripts from there. A planner script (`main_*.py`) solves the planning problem and saves the plan in `data/`; a rollout script (`run_*.py`) simulates the closed loop from that plan and saves the rollouts next to it. Every script takes the variant: `ours` (default), `CE` (certainty equivalent) or `nonrobust` (NR in the paper), then the number of rollouts, `--index` for another start state and `--seed` for other disturbances. The parking lot and quadrotor rollouts render each camera image in PyBullet and pass it through DINOv2, which opens a window.

| Result | Experiment | Commands, from the folder | Time |
| --- | --- | --- | --- |
| Fig. 1 (a, b) | humanoid | `expe/humanoid`: `python main_G1_of.py`, `python run_G1.py`, `python plot_rollout.py` | hours |
| Fig. 1 (c–e) | TurtleBot | `expe/hardware`: `python turtlebot_plan.py`, then the robot, then `python plot_rollout.py` | seconds |
| Fig. 3 | light-dark | `expe/light-dark`: `python main_light_dark.py`, `python plot.py`, `python plot_scaling.py` | seconds |
| Fig. 4 | 4D car | `expe/parking_lot`: `python main_parking_lot.py` for each variant, `python run_parking_lot_dino.py` for `ours` and `nonrobust`, `python plot.py` | minutes |
| Fig. 5 | quadrotor | `expe/quad_perception`: `python main_quad10d_perception.py` for each variant, `python run_quad_dino.py` for `ours` and `nonrobust`, `python plot_with_baselines.py` | minutes |
| Table I | all four | the sweeps below | hours |
| Table II | 4D car | `expe/parking_lot`: `python train_error_bound.py`, `python verify_perception.py` | |

For example, Fig. 4:

```
cd expe/parking_lot
for variant in ours CE nonrobust; do python main_parking_lot.py $variant; done
python run_parking_lot_dino.py ours 50
python run_parking_lot_dino.py nonrobust 50
python plot.py                                    # imgs/parking_lot_full.png
```

**Table I** averages 15 random initial states with 50 rollouts each. A sweep solves the plan of each start and variant, runs its rollouts and writes one row per run in `sweep.csv`; run it from the experiment's folder:

```
STARTS=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14
python -m vision_sls.experiments.sweep light-dark  --vary variant=ours,CE,nonrobust --vary index=$STARTS --output table1/light-dark
python -m vision_sls.experiments.sweep parking-lot --vary variant=ours,CE,nonrobust --vary index=$STARTS --output table1/parking-lot
python -m vision_sls.experiments.sweep quadrotor   --vary variant=ours,CE,nonrobust --vary index=$STARTS --output table1/quadrotor
python -m vision_sls.experiments.sweep humanoid    --vary variant=ours,CE,nonrobust --seed 0 --output table1/humanoid   # one start, from expe/humanoid
```

`--jobs 4` runs four settings at a time; keep one for the parking lot and the quadrotor, whose rollouts open a PyBullet window each. The success rate (SR) and constraint-violation rate (CVR) of each variant are the means of the columns `success_rate` and `violation_rate` over its rows:

```
python -c "import csv, sys, statistics as s; rows = list(csv.DictReader(open(sys.argv[1])))
for v in ('ours', 'CE', 'nonrobust'):
    r = [x for x in rows if x['variant'] == v and x['success_rate']]
    print(v, 'SR %.2f%%' % (100 * s.mean(float(x['success_rate']) for x in r)), 'CVR %.2f%%' % (100 * s.mean(float(x['violation_rate']) for x in r)))" table1/parking-lot/sweep.csv
```

Notes on single results:

- **Fig. 3 (a, b).** `plot_scaling.py` plots the solve times and tube costs measured for horizons 20 to 60, written in the script. To measure them again, change `N` of `light_dark` in `src/vision_sls/experiments/scenarios.py` and run `main_light_dark.py` (ours) and `run_benchmark_SDP.py` (MOSEK). Solve times depend on the computer.
- **Fig. 1 (c–e), hardware.** `turtlebot_plan.py` solves the plan that ran on the robot (variant CE) into `data/turtlebot_CE_0.npz`. It needs `casadi<3.8`: the OSQP of later versions finds another plan. The runs on the TurtleBot 4 use the ROS 2 repository; `plot_rollout.py` plots the three runs in `visited_poses_DINO_*.npz`.
- **Fig. 1 (a, b), humanoid.** `run_G1.py` simulates with the model's measurements and saves a PyBullet video of the first rollout in `video_frames`.
- **Table II.** `train_error_bound.py` fits the bound to 250 calibration points; for the other columns, change `sample_num` in the script and the file name that `verify_perception.py` loads. The calibration data of the 4D car (`expe/parking_lot/data`) and the data of the TurtleBot (`expe/hardware/dataset`) are in this repository.
- **Not in this repository, nor in the original one:** the training images and training scripts of the car's and quadrotor's perception networks, the calibration data of the quadrotor, the F1/10 comparison (Sec. VIII-A), the camera frames of Fig. 1 (e), and the other 14 initial states of the humanoid. The trained networks and the fitted bounds of each experiment are included.
- **SDP benchmark of the 4D car.** `expe/parking_lot/run_benchmark_SDP.py` solves the parking lot with MOSEK in about 15 minutes.

Each plan and each set of rollouts comes with a record of the same name, such as `data/unicycle_of_perception_0.json`: configuration, outcome, commit and package versions. `--config <record>` repeats a run. If the solver doesn't converge, the plan isn't saved and the record ends in `.failed.json`.


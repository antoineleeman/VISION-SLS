# VISION-SLS: Safe Perception-Based Control from Learned Visual Representations via System Level Synthesis

Antoine P. Leeman\*, Shuyu Zhan\*, Melanie N. Zeilinger, Glen Chou (\* equal contribution)
ETH Zürich and Georgia Institute of Technology

Robotics: Science and Systems (RSS) 2026 · [arXiv:2604.24894](https://arxiv.org/abs/2604.24894) (extended version) · [ROS 2 code of the hardware experiment](https://github.com/nexuszhan/turtlebot4_ws/tree/main)

VISION-SLS plans safe output-feedback controllers for robots that see the world through a camera. A map learned on pretrained visual features (DINOv2) turns each image into a low-dimensional measurement, with an error bound that depends on the state. System Level Synthesis then optimizes a causal affine output-feedback policy whose reachable tube satisfies the constraints for every error within that bound. The solver combines sequential convex programming with Riccati recursions. This repository contains the solver, the experiments on the light-dark problem, a 4D car, a 10D quadrotor and a 59D humanoid, and the planner of the TurtleBot hardware experiment.

## Installation

```
git clone https://github.com/trustworthyrobotics/VISION-SLS.git
cd VISION-SLS
conda env create -f safe-perception-sls.yml && conda activate safe-perception-sls   # Linux
conda env create -f environment-macos.yml && conda activate vision-sls             # macOS (Apple silicon)
pip install -e ".[dev,images]"
```

The `images` extra installs PyBullet and PyTorch, which the rollouts through the camera and DINOv2 need; leave it out to run the planners only. The SDP benchmarks need a [MOSEK license](https://www.mosek.com/products/academic-licenses/) in `~/mosek/mosek.lic`. The first run compiles the Riccati recursions with Numba, which takes a minute.

The humanoid needs its compiled dynamics. The repository has the Linux version (`src/vision_sls/dyn/G1/G1_ddyn.so`). On macOS, build `G1_ddyn.dylib` once, with Pinocchio in an environment of its own:

```
conda create -n pinocchio -c conda-forge python=3.10 pinocchio casadi
conda activate pinocchio
cd src/vision_sls/dyn/G1
python generate_ddyn.py
clang -fno-global-isel -fPIC -shared G1_ddyn.c -o G1_ddyn.dylib
```

Check the installation with `pytest -m "not regression"` (a few minutes). `pytest -m regression` also solves each planning problem and compares the plan with the one stored in `tests/golden`.

## Reproducing the paper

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
- **Table II.** The training data of the error bounds is not in this repository, nor are the perception networks' training sets. The trained networks and the fitted bounds of each experiment are.
- **SDP benchmark of the 4D car.** `expe/parking_lot/run_benchmark_SDP.py` solves the parking lot with MOSEK in about 15 minutes.

Each plan and each set of rollouts comes with a record of the same name, such as `data/unicycle_of_perception_0.json`: configuration, outcome, commit and package versions. `--config <record>` repeats a run. If the solver doesn't converge, the plan isn't saved and the record ends in `.failed.json`.

## Using the code

`solver.solve(...)` returns an `SCPSolution`, with entries such as `solution.primal_x` or `solution["primal_x"]`. `success` means that there is a plan; check `solution.converged` before you rely on it. If the solver stopped at `max_iterations`, the plan may not follow the nonlinear dynamics exactly.

`python -m vision_sls.experiments <scenario> [variant] [rollouts]` runs any experiment from any folder; `--help` lists the options, `--output` selects where the results go, and `--set tolerance=1e-4` changes an option of `SolverConfig`. The scenarios are `light-dark`, `parking-lot`, `quadrotor`, `humanoid`, `turtlebot` and `parking-lot-sdp`.

An experiment can also be a YAML file, which groups what the plan and what the rollouts depend on; `expe/configs` has examples, and `ExperimentConfig.to_yaml()` writes any configuration in this form:

```yaml
scenario: parking-lot
plan:
  variant: ours
  solver: {tolerance: 1.0e-4}
rollouts:
  count: 50
  simulator: model
  perception: model
  true_model: {"E*": 2}
```

`python -m vision_sls.experiments --config expe/configs/parking-lot-sensitivity.yaml` runs it; options on the command line override the file, and a sweep takes it as the base of its grid.

The code is one package, `vision_sls`, in `src/vision_sls`. Each part has one job and meets the others through the interfaces of `interfaces.py`:

| Part | Job | Knows nothing of |
| --- | --- | --- |
| `solver` | our method. `SCP_OF_SLS` plans for a nonlinear model, `SolverConfig` lists its options, and `tube=` selects how the tube is computed: `RiccatiTube()` (default, fast) or `MosekTube()` (SDP benchmark) | simulators, networks, figures |
| `dyn` | dynamics and measurement models | simulators, networks |
| `control` | policies (controllers) for a batch of environments: `SLSPolicy` (output feedback from the plan), `OpenLoopPolicy` | simulators, networks |
| `simulation` | `ModelSimulator` steps a model, possibly with other coefficients than the planner's (`true_model`); `pybullet_scenes` renders the camera images | the solver |
| `perception` | `ModelSensor` (the model's measurement equation), `DinoPerception` (images through DINOv2 and a trained head), and the learned noise bounds | the solver |
| `evaluation` | `Evaluator` runs the rollouts as one batch, gives each policy only what it observes, and measures success and constraint violations | which simulator, network or policy |
| `experiments` | the problems of the paper (`scenarios.py`), the registry of components (`components.py`), the runner, sweeps and run records | |

`perception_utils` (networks, datasets and training) and `util` (plots, checks and geometry) are not redesigned yet.

To add a simulator, perception or controller, write a class that follows its interface and register it in `experiments/components.py`; a scenario names the defaults of its rollouts.

A controller follows the `Policy` protocol: `reset(env_ids)` restarts some environments of the batch, `act(observations)` returns the inputs of all of them, `[num_envs, nu]`. It does not inherit from anything, so a PPO, diffusion or imitation policy from another library fits as it is; if it sets `device`, it gets torch tensors on that device. Its `information` declares what it `observes` at each step (`measurement`, `state` or `image`) and what it `knows` beforehand (`plan`, `model`, ...). The evaluator gives it only that, writes it in the run record, and `sweep.csv` has a column for each; a sweep warns when its policies are not given the same. The same interface does not make a comparison fair: a policy that observes the true state is not comparable with one that measures through the camera. The noise bounds were fitted on the images of one simulator through one network, and only hold for that pair.

Import from `vision_sls` (`from vision_sls.solver.SCP_OF_SLS import ...`); the old top-level paths (`from solver...`) are gone. If you installed an earlier version, run `pip uninstall safe-perception-sls` first.

The rollouts can use other components and another robot than the planner's model:
   - `--simulator model --perception model` simulates with the model's measurement equation, without images: fast, and no window
   - `--controller open-loop` applies the nominal inputs only
   - `--disturbance uniform` draws other disturbances: `light-dark`, `worst-cases-first`, `uniform` or `one-state-down`
   - `--video` renders the first rollout through the scene's camera when the simulator doesn't
   - `--true "E*=2"` multiplies a coefficient of the simulated robot, `--true dt=0.2` replaces one; the planner keeps its own. The coefficients are the model's attributes, such as `E` (process noise) of the parking lot, `kT` or `dvx` of the quadrotor, `noise` of light-dark

Such rollouts have the components in their file name, so they don't replace those of the paper.

A sweep runs a grid of such settings and gathers the success and violation rates in `sweep.csv`; each plan is solved once and reused by later sweeps in the same folder:

```
python -m vision_sls.experiments.sweep parking-lot --simulator model --perception model \
    --vary "true.E*=1,2,4" --vary variant=ours,nonrobust --output sweeps/parking --jobs 4
```

A sweep varies any of these, and `set.<option>` or `true.<coefficient>`, over a grid: `--vary "true.E*=1,2,4" --vary variant=ours,nonrobust`.

## Citation

```bibtex
@inproceedings{leeman2026visionsls,
  title     = {{VISION-SLS}: Safe Perception-Based Control from Learned Visual Representations via System Level Synthesis},
  author    = {Leeman, Antoine P. and Zhan, Shuyu and Zeilinger, Melanie N. and Chou, Glen},
  booktitle = {Robotics: Science and Systems (RSS)},
  year      = {2026},
  note      = {Extended version: arXiv:2604.24894}
}
```

## License

MIT, see [LICENSE](LICENSE).

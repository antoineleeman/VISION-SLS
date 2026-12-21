## Environment Setup (MiniConda)

1. Clone the repository and fetch branches:
   - `git clone --single-branch --branch main https://github.com/trustworthyrobotics/VISION-SLS.git`
   - `cd VISION-SLS`

2. Create a Conda environment and install dependencies:
   - Linux: `conda env create -f safe-perception-sls.yml && conda activate safe-perception-sls`
   - macOS (Apple silicon): `conda env create -f environment-macos.yml && conda activate vision-sls`
   - `pip install -e ".[dev]"`; add `images` for the rollouts through PyBullet and DINOv2: `pip install -e ".[dev,images]"`

The SDP benchmarks and the error-bound fits need a [MOSEK license](https://www.mosek.com/products/academic-licenses/) in `~/mosek/mosek.lic`.

Check the installation with `pytest`. The regression tests compare each plan with the one stored in `tests/golden`; run `pytest -m "not regression"` to skip them. Before opening a pull request, also run `ruff check .` and `mypy`.

The ROS2 code for running hardware experiment is in [this repo](https://github.com/nexuszhan/turtlebot4_ws/tree/main). 

## Introduction to Repo Layout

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

The expe directory has one short script per experiment, each a front for `python -m vision_sls.experiments <scenario>`:

| Folder | Scenario | Plan | Rollouts |
| --- | --- | --- | --- |
| `light-dark` | `light-dark` | `main_light_dark.py` (also simulates) | |
| `parking_lot` | `parking-lot` | `main_parking_lot.py` | `run_parking_lot_dino.py` (PyBullet and DINOv2) |
| `quad_perception` | `quadrotor` | `main_quad10d_perception.py` | `run_quad_dino.py` (PyBullet and DINOv2) |
| `humanoid` | `humanoid` | `main_G1_of.py` | `run_G1.py` (model measurements, PyBullet video) |
| `hardware` | `turtlebot` | `turtlebot_plan.py` (variant CE, as on the robot; needs `casadi<3.8`) | on the robot, see the ROS 2 repository |
| `light-dark` | `light-dark` with `tube=mosek` | `run_benchmark_SDP.py` (also simulates) | |
| `parking_lot` | `parking-lot-sdp` | `run_benchmark_SDP.py` | |

The training of the perception networks and noise bounds (`train_*.py`) and the figures (`plot*.py`) are scripts of their own.

## Running the Experiments

Run each script from its own folder, for example:

```
cd expe/parking_lot
python main_parking_lot.py              # plan
python run_parking_lot_dino.py          # closed-loop rollouts with DINOv2 in PyBullet (opens a window)
```

The planner scripts and the parking lot and quadrotor rollout scripts take the same optional arguments; `--help` lists them:
   - the variant, `ours` (default), `CE` (certainty equivalent) or `nonrobust`, then the number of rollouts: `python run_parking_lot_dino.py nonrobust 5`
   - `--index 3` for another start and goal, `--seed 1` for other disturbances, `--set tolerance=1e-4` for any option of `SolverConfig`

`python -m vision_sls.experiments parking-lot CE` runs a planner from any folder; `--output` selects where the results go. The humanoid needs its data files, so run it from `expe/humanoid`.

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

Each plan and each set of rollouts comes with a record of the same name, such as `data/unicycle_of_perception_0.json`: configuration, outcome, commit and package versions. `--config <record>` repeats the run. If the solver doesn't converge, the plan isn't saved and the record ends in `.failed.json`.

The baseline plots (`parking_lot/plot.py`, `quad_perception/plot_with_baselines.py`) need the plans of all three variants and the rollouts of `ours` and `nonrobust`.

The humanoid scripts need compiled G1 dynamics. The repository has the Linux version (`src/vision_sls/dyn/G1/G1_ddyn.so`). On macOS, build `G1_ddyn.dylib` once, with Pinocchio in its own environment:

```
conda create -n pinocchio -c conda-forge python=3.10 pinocchio casadi
conda activate pinocchio
cd src/vision_sls/dyn/G1
python generate_ddyn.py
clang -fno-global-isel -fPIC -shared G1_ddyn.c -o G1_ddyn.dylib
```

## Reading the Result

`solver.solve(...)` returns an `SCPSolution`, with entries such as `solution.primal_x` or `solution["primal_x"]`. `success` means that there is a plan; check `solution.converged` before you rely on it. If the solver stopped at `max_iterations`, the plan may not follow the nonlinear dynamics exactly.

## Tips

For the first time running our algorithm with parallel double Riccati enabled, the numba function can take some time to compile. 

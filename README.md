## Environment Setup (MiniConda)

1. Clone the repository and fetch branches:
   - `git clone --single-branch --branch main https://github.com/trustworthyrobotics/VISION-SLS.git`
   - `cd VISION-SLS`

2. Create a Conda environment and install dependencies:
   - Linux: `conda env create -f safe-perception-sls.yml && conda activate safe-perception-sls`
   - macOS (Apple silicon): `conda env create -f environment-macos.yml && conda activate vision-sls`
   - `pip install -e ".[dev]"`

The SDP benchmarks and the error-bound fits need a [MOSEK license](https://www.mosek.com/products/academic-licenses/) in `~/mosek/mosek.lic`.

Check the installation with `pytest`. The regression tests compare each plan with the one stored in `tests/golden`; run `pytest -m "not regression"` to skip them. Before opening a pull request, also run `ruff check .` and `mypy`.

The ROS2 code for running hardware experiment is in [this repo](https://github.com/nexuszhan/turtlebot4_ws/tree/main). 

## Introduction to Repo Layout

The code is one package, `vision_sls`, in `src/vision_sls`:
   - `dyn`: dynamics and measurement models used in the experiments
   - `solver`: our method. `SCP_OF_SLS` plans for a nonlinear model, `SolverConfig` lists its options, and `tube=` selects how the tube is computed: `RiccatiTube()` (default, fast) or `MosekTube()` (SDP benchmark)
   - `perception_utils`: perception networks, datasets and training
   - `util`: plots, checks and geometry

The old import paths (`from solver.SCP_OF_SLS import ...`) still work, with a deprecation warning. If you installed an earlier version, run `pip uninstall safe-perception-sls` first.

The expe directory contains code for running experiments. 
   - main_*.py runs our robust MPC algorithm and saves the plan to a .npz file
   - run_*.py runs the plan in a simulated environment

## Running the Experiments

Run each script from its own folder, for example:

```
cd expe/parking_lot
python main_parking_lot.py              # plan
python run_parking_lot_dino.py          # closed-loop rollouts with DINOv2 in PyBullet (opens a window)
```

The parking lot and quadrotor scripts take an optional variant, `ours` (default), `CE` (certainty equivalent) or `nonrobust`.
The rollout scripts also take the number of rollouts, for example `python run_parking_lot_dino.py nonrobust 5`.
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

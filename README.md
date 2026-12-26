# VISION-SLS: Safe Perception-Based Control from Learned Visual Representations via System Level Synthesis

**Antoine P. Leeman\*, Shuyu Zhan\*, Melanie N. Zeilinger, Glen Chou** (\* equal contribution) · ETH Zürich and Georgia Tech

**RSS 2026** · [Paper (arXiv)](https://arxiv.org/abs/2604.24894) · [Project page and videos](https://trustworthyrobotics.github.io/VISION-SLS/) · [Hardware code (ROS 2)](https://github.com/nexuszhan/turtlebot4_ws/tree/main)

<p align="center"><img src="docs/media/humanoid.gif" width="360" alt="The 59-dimensional G1 humanoid following a plan of VISION-SLS"></p>

A robot that steers from camera images never knows its state exactly: what it sees depends on where it is, and so does how wrong its estimate can be. VISION-SLS plans a trajectory **and** a feedback controller that keep the robot safe for every perception error within a learned bound, so constraints such as obstacles hold with a guarantee, not on average.

<p align="center"><img src="docs/media/method.png" width="760" alt="Each camera image goes through DINOv2 features and a learned map to a low-dimensional measurement; the SLS controller turns the measurements into inputs"></p>

1. **Perception.** Each camera image goes through a pretrained vision model (DINOv2) and a small learned map to a low-dimensional measurement, with an error bound that depends on the state and is calibrated on data.
2. **Planning.** System Level Synthesis optimizes the nominal trajectory and a causal output-feedback controller together, so that the whole tube of possible trajectories satisfies the constraints. Where perception is poor, the plan moves the robot to see better first.
3. **Solver.** Sequential convex programming with Riccati recursions solves this nonconvex problem in seconds, where a generic SDP solver takes minutes.

## Results

Success rate in closed loop, under random disturbances, against a certainty-equivalent (CE) and a non-robust (NR) controller (Table I of the paper):

| | Ours | CE | NR |
| --- | --- | --- | --- |
| Light-dark | **100%** | 90.1% | 87.7% |
| 4D car, through the camera | **98.5%** | 93.5% | 48.1% |
| 10D quadrotor, through the camera | **100%** | 100% | 29.5% |
| 59D humanoid | **100%** | 100% | 2% |

On a TurtleBot 4 steering from its onboard camera, all 3 runs stayed inside the planned tube and avoided the furniture.

### What you can reproduce

- **On any computer:** the light-dark results, all plans, and the 4D car with its recorded perception errors instead of the camera.
- **With matching hardware:** the rollouts of the 4D car and the quadrotor through the camera. The rendered images may differ between GPUs, and the perception networks were trained on those of an NVIDIA GPU on Linux, so other hardware may need its own training. For macOS on an M1 we propose a fix of the images of the 4D car, which still differ slightly from the original ones; those of the quadrotor need none.
- **Not from this repository:** the TurtleBot runs, which need the robot, and what was not published, such as 14 of the 15 starts of the humanoid: we draw random ones instead.

### Reproduction status

Every numerical result of the paper, and what we measured on one laptop (MacBook with Apple M1) with this repository and the settings of the paper. Last update: 26 December 2026.

- **Exact:** the same number, to the digits that the paper gives.
- **Approximate:** the same conclusion and a similar magnitude; the note tells what differs.
- **Not reproduced:** not possible with this repository alone.
- **Additional:** our own experiment, not one of the paper.

Rates are success / constraint violation, averaged over the starts.

| Result | Paper | Here | Status | Note |
| --- | --- | --- | --- | --- |
| **Light-dark** (Table I), ours | 100% / 0% | 100% / 0% | Exact | |
| Light-dark, CE | 90.13% / 9.87% | 90.13% / 9.87% | Exact | |
| Light-dark, NR | 87.73% / 12.27% | 87.73% / 12.27% | Exact | |
| **4D car, camera** (Table I), ours | 98.53% / 1.6% | 100% / 1.3% | Approximate | 15 starts x 10 rollouts; images corrected and network trained further for the M1 |
| 4D car, camera, CE | 93.47% / 6.53% | 93.3% / 6.7% | Approximate | as above |
| 4D car, camera, NR | 48.13% / 55.87% | 52.7% / 47.3% | Approximate | as above; planned without the cost that gathers information (variant `nonrobust-CE`), which we assume for Table I |
| 4D car, camera, NR with information gathering | | 10.0% / 96.7% | Additional | as above; variant `nonrobust` |
| 4D car, learned CBF baseline | 65.47% / 27.93% | 65.9% / 33.2% | Approximate | network trained again; single starts differ |
| **10D quadrotor, camera** (Table I), ours | 100% / 0% | 100% / 0% | Approximate | 15 starts x 50 rollouts, as in the paper; network trained again and noise bound fitted again on the M1 |
| 10D quadrotor, camera, CE | 100% / 0% | 100% / 0% | Approximate | as above |
| 10D quadrotor, camera, NR | 29.47% / 92.8% | 34.0% / 74.0% | Approximate | as above |
| **59D humanoid** (Table I), ours | 100% / 0% | 100% / 0% | Approximate | the published start, and 15 random ones near it with the same plan |
| 59D humanoid, CE | 100% / 0% | 100% / 0% | Approximate | the same plan as ours, as in the paper: the noise bound is constant |
| 59D humanoid, NR | 2% / 98% | 66.7% / 100% | Approximate | the violation rate; more rollouts reach the goal here. The planned inputs without feedback, which we assume for Table I, from the 15 random starts |
| 59D humanoid, NR with feedback | | 100% / 0% | Additional | the published start, and the 15 random ones |
| **F1/10 car with LiDAR**, ours: safe rollouts | 100% | 100% | Approximate | network trained again, LiDAR written anew |
| F1/10 car, controller of Yang et al. | 93% | 100% | Approximate | written after their article, in the hallway before its corner; 0% without its margin (16% in the article) |
| **Coverage of the error bound** (Table II), 50 / 100 / 250 / 500 / 1500 points | 91.4 / 92.2 / 97.4 / 99 / 99% | 86.2 / 90.8 / 95.8 / 95.7 / 96.8% | Approximate | another choice of points and another solver |
| Coverage of the TurtleBot's constant bound | 99.8% | 99.8% | Exact | on the published data |
| **Tube cost** (Fig. 3), ours, horizons 20 to 60 | 659.6 to 1200.4 | 659.6 to 1200.4 | Exact | |
| Tube cost (Fig. 3), MOSEK | 659.6 to 1200.4 | 659.6 to 1200.4 | Exact | needs a licence |
| Solve time (Fig. 3), ours, horizons 20 to 60 | 1.1 to 9.3 s | 0.5 to 3.0 s | Approximate | depends on the computer |
| Solve time (Fig. 3), MOSEK | 52 to 727 s | 54 to 1256 s | Approximate | depends on the computer |
| **Planning**, light-dark | 17 iterations, 1.2 s | 17 iterations, 0.5 s | Iterations exact | times depend on the computer |
| Planning, 4D car | 20 iterations, 3.6 s | 20 iterations, 2.2 s | Iterations exact | |
| Planning, 10D quadrotor | 5.6 s | 5.1 s | Approximate | |
| Planning, 59D humanoid | 20 iterations, 3.2 h | 20 iterations, 2.7 h | Iterations exact | stops at the limit of 20 iterations, as in the paper |
| Planning, TurtleBot | 20 iterations, 5.8 s | 20 iterations, 19.5 s | Iterations exact | ours; the plan that ran on the robot (CE): 6 iterations, 5.3 s |
| **TurtleBot 4**: runs inside the tube | 3 of 3 | | Not reproduced | needs the robot; the recorded runs are here |

[Reproducing the paper](docs/reproduce.md#what-you-can-reproduce) has the commands, the check of your computer's images and the training recipe.

## Installation

```
git clone https://github.com/trustworthyrobotics/VISION-SLS.git && cd VISION-SLS
conda create -n vision-sls python=3.10 && conda activate vision-sls       # Linux
conda env create -f environment-macos.yml && conda activate vision-sls    # macOS (Apple silicon)
pip install -c requirements.lock -e ".[dev,images]"     # leave out images to run the planners only, without PyBullet and DINOv2
pytest -m "not regression"         # a minute
```

`requirements.lock` has the versions that the tests run with.

## Quick start

From the root of the repository:

```
# Light-dark: plan, then 50 rollouts, in seconds
python -m vision_sls.experiments light-dark

# The 4D car, simulated with twice the process noise it was planned for: plan, then simulate
python -m vision_sls.experiments --config expe/configs/parking-lot-sensitivity.yaml
python -m vision_sls.experiments --config expe/configs/parking-lot-sensitivity.yaml --simulate-only

# The 4D car through the camera and DINOv2 (opens a PyBullet window; the rates need matching hardware, see above)
(cd expe/parking_lot && python main_parking_lot.py && python run_parking_lot_dino.py ours 10)
```

Each run writes its plan, its rollouts and a record of its configuration in `data/`.

## Documentation

- [Reproducing the paper](docs/reproduce.md): the commands behind each figure and table.
- [The code](docs/code.md): the components (planner, policy, simulator, perception, evaluator), how to add one, experiment files, sweeps over model coefficients.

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

MIT, see [LICENSE](LICENSE). The robot models and some images come from others, see [THIRD_PARTY.md](THIRD_PARTY.md).

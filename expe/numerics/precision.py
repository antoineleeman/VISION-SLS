"""What single precision costs and gains: solve the experiments of the paper with the tube in float64 and in float32.

    python precision.py [light-dark parking-lot quadrotor] [--rollouts 100] [--output .]

Writes data/precision.csv and prints it. The QP and IPOPT take float64 in both; the controller has the precision of its
tube. The rollouts have the measurement equation of the model instead of images.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from vision_sls.control import SLSPolicy
from vision_sls.evaluation import Evaluator
from vision_sls.experiments import ExperimentConfig
from vision_sls.experiments.scenarios import DISTURBANCES, make_scenario
from vision_sls.interfaces import Plan
from vision_sls.perception import ModelSensor
from vision_sls.simulation import ModelSimulator
from vision_sls.solver.parallel_riccati import generate_observer_Phi, generate_state_Phi
from vision_sls.solver.tube import LinearSystem, SystemResponse, TubeWeights
from vision_sls.util.SLS import SLS

REPEATS = 50  # of the tube synthesis, for its time


def conditioning(system: LinearSystem, weights: TubeWeights, eta: np.ndarray, eta_f: np.ndarray) -> float:
    """Largest condition number of the matrices that the Riccati recursions solve with."""
    s, N, nx = system, system.N, system.nx
    *_, S = generate_state_Phi(N, nx, s.nu, s.A, s.B, weights.Q, weights.R, weights.Q_f, eta, eta_f, s.G, s.Gf)
    *_, S_observer = generate_observer_Phi(N, nx, s.ny, s.A, s.C, s.E, s.F)
    Gu = s.G[:, nx:]
    feedback = [weights.R + (Gu.T * eta[k, j]) @ Gu + s.B[k].T @ S[k + 1, j] @ s.B[k] for j in range(N) for k in range(j, N)]
    observer = [s.F[k] @ s.F[k].T + s.C[k - 1] @ S_observer[N, k - 1] @ s.C[k - 1].T for k in range(1, N + 1)]
    return max(np.linalg.cond(np.array(matrices)).max() for matrices in (feedback, observer))


def response_error(system: LinearSystem, response: SystemResponse) -> float:
    """Largest error of the system level constraints: the responses are those of the closed loop only if they hold."""
    s, N, nx = system, system.N, system.nx
    shift = np.kron(np.eye(N + 1, k=-1), np.eye(nx))
    A, B = (np.zeros((nx * (N + 1), n * (N + 1))) for n in (nx, s.nu))
    A[:-nx, :-nx], B[:-nx, :-s.nu] = map(SLS.convert_list_to_blk_matrix, (s.A, s.B))
    xx, ux, xy, uy = (matrix.astype(float) for matrix in response.matrices().values())
    dynamics = np.eye(nx * (N + 1)) - shift @ A
    return max(np.abs(dynamics @ xx - shift @ B @ ux - np.eye(nx * (N + 1))).max(), np.abs(dynamics @ xy - shift @ B @ uy).max())


def solve(name: str, precision: str, rollouts: int) -> tuple[dict, dict]:
    config = ExperimentConfig(name, rollouts=rollouts, solver={"precision": precision, "parallel": True, "verbose": False})
    scenario = make_scenario(config)
    solver, m = scenario.make_solver(config), scenario.model
    solver.solve(scenario.x0, scenario.xG, scenario.obstacles)  # compiles
    solver.reset()
    start = time.perf_counter()
    solution = solver.solve(scenario.x0, scenario.xG, scenario.obstacles)
    seconds = time.perf_counter() - start

    fast, it = solver.fast_SLS_solver, solver.current_iteration
    system, duals = fast.linear_system(), (np.nan_to_num(it.dual_eta), it.dual_eta_f)
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        response = fast.synthesize_tube(*duals)
        times.append(time.perf_counter() - start)
    exact = LinearSystem.stack(*(getattr(it, f"{key}_list") for key in "ABCEF"), m.G, m.Gf)

    plan = Plan(solution.primal_x, solution.primal_u, *(solution[f"Phi_{key}_mat"] for key in ("xx", "ux", "xy", "uy")))
    evaluator = Evaluator(m, DISTURBANCES["uniform"], scenario.obstacles, scenario.position_dims)
    policy = SLSPolicy(plan, m.C, rollouts)
    assert policy.gain.dtype == precision
    result = evaluator.run(plan, scenario.x0, ModelSimulator(m), policy, ModelSensor(m), rollouts, config.seed)
    rates = evaluator.metrics(result["rollout_states"])
    row = {"experiment": name, "precision": precision, "status": solution.status.value, "iterations": solution.iterations + 1,
           "solver [s]": seconds, "tube [ms]": 1e3 * float(np.median(times)),
           "tube memory [MB]": sum(tensor.nbytes for tensor in response.tensors().values()) / 1e6,
           "condition number": conditioning(exact, fast.weights, *duals), "largest dual": max(d.max() for d in duals),
           "response error": response_error(exact, response), "dynamics error": solution.dynamics_error,
           "constraint violation": solution.max_constraint_violation, **rates}
    return row, {"plan": solution.primal_x, "tube": solution.backoff, "rollouts": result["rollout_states"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="*", default=["light-dark", "parking-lot", "quadrotor"])
    parser.add_argument("--rollouts", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("."))
    args = parser.parse_args()
    rows = []
    for name in args.experiments:
        (double, exact), (single, rounded) = (solve(name, precision, args.rollouts) for precision in ("float64", "float32"))
        for key in exact:  # how far single precision moves the results
            double[f"{key} difference"], single[f"{key} difference"] = 0.0, float(np.abs(rounded[key] - exact[key]).max())
        rows += [double, single]
    path = args.output / "data" / "precision.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for key in rows[0]:
        print(f"{key:22}", *(f"{row[key]:>12.3g}" if isinstance(row[key], float) else f"{row[key]!s:>12}" for row in rows))


if __name__ == "__main__":
    main()

"""Plan, simulate and record an experiment."""

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

from vision_sls.experiments.config import VARIANTS, ExperimentConfig
from vision_sls.experiments.record import file_hash, write_record
from vision_sls.experiments.rollout import Sensor, evaluate, simulate
from vision_sls.experiments.scenarios import SCENARIOS, make_scenario

PLAN_ENTRIES = {"nominal_traj": "primal_x", "nominal_input": "primal_u", "initial_traj": "initial_x",
                "initial_backoff_x": "initial_backoff_x", "Phi_xx": "Phi_xx_mat", "Phi_ux": "Phi_ux_mat",
                "Phi_xy": "Phi_xy_mat", "Phi_uy": "Phi_uy_mat", "backoff": "backoff", "backoff_x": "backoff_x",
                "backoff_f": "backoff_f"}


class PlanningError(RuntimeError):
    """There is no plan that can be relied on."""


def plan(config: ExperimentConfig, output: Path = Path(".")) -> Path:
    """Solve the experiment. Writes data/<name>.npz, its record and a figure.

    Without a usable plan it writes data/<name>.failed.json only, and keeps the files of an earlier run.
    """
    scenario = make_scenario(config)
    solver = scenario.make_solver(config)
    name, _ = scenario.file_names(config)
    path = output / "data" / f"{name}.npz"

    start = time.perf_counter()
    solution = solver.solve(scenario.x0, scenario.xG, scenario.obstacles)
    seconds = time.perf_counter() - start
    print(f"total runtime: {seconds:.3f}s")

    usable = solution.converged or (solution.success and not scenario.needs_convergence)
    if usable:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **{key: np.array(solution[entry]) for key, entry in PLAN_ENTRIES.items()})
    write_record(path.with_suffix(".json" if usable else ".failed.json"), config, solver=asdict(solver.config), status=solution.status.value,
                 iterations=None if solution.iterations is None else solution.iterations + 1, cost=solution.cost,
                 cost_nominal=solution.cost_nominal, cost_tube=solution.cost_tube, seconds=round(seconds, 3),
                 sha256=file_hash(path) if usable else None)
    if not usable:
        raise PlanningError(f"{name}: plan not saved, the solver stopped with status {solution.status.value}")

    if scenario.plot:
        from vision_sls.experiments.plot import plot_plan

        plot_plan(scenario.model, solution, scenario.obstacles, name, output / "imgs" / f"{name}.png")
    return path


def save_rollouts(config: ExperimentConfig, sense: Sensor | None = None, output: Path = Path("."), offset: Any = 0.0,
                  extra: dict[str, Any] | None = None) -> dict[str, float]:
    """Simulate the stored plan. Writes data/<name>.npz and its record.

    :param sense: measurement from (rollout, time step, state, noise), the sensor model by default
    :param offset: from the states of the plan to those that the sensor measures
    :param extra: filled by sense, saved with the rollouts
    """
    scenario = make_scenario(config)
    m = scenario.model
    if scenario.sample is None:
        raise ValueError(f"{config.scenario} has no disturbances for rollouts")
    if sense is None:
        def sense(rollout, t, state, noise):
            return np.array(m.measurement(state, noise))

    plan_name, name = scenario.file_names(config)
    plan_path, path = output / "data" / f"{plan_name}.npz", output / "data" / f"{name}.npz"
    with np.load(plan_path) as file:
        stored = dict(file)
    result = simulate(m, stored, scenario.x0, sense, scenario.sample, config.rollouts, config.seed, offset)
    np.savez(path, **result, **(extra or {}))
    rates = evaluate(m, result["rollout_states"], scenario.obstacles, scenario.position_dims)
    write_record(path.with_suffix(".json"), config, **rates, plan_sha256=file_hash(plan_path), sha256=file_hash(path))
    print(f"test {config.index}")
    print(f"success rate: {rates['success_rate']:.2%}")
    print(f"constraint violation rate: {rates['violation_rate']:.2%}")
    return rates


def option(text: str) -> tuple[str, Any]:
    key, separator, value = text.partition("=")
    if not separator:
        raise argparse.ArgumentTypeError(f"expected name=value, got {text!r}")
    try:
        return key, json.loads(value.lower() if value in ("True", "False") else value)
    except json.JSONDecodeError:
        return key, value


def parse(argv: Sequence[str] | None = None, scenario: str | None = None) -> tuple[ExperimentConfig, Path]:
    """Read the command line. The scripts in expe fix the scenario."""
    parser = argparse.ArgumentParser(description=__doc__)
    if scenario is None:
        parser.add_argument("scenario", nargs="?", choices=SCENARIOS)
    parser.add_argument("variant", nargs="?", choices=VARIANTS, help="default: ours")
    parser.add_argument("rollouts", nargs="?", type=int, help="number of simulations, default: 50")
    parser.add_argument("--index", type=int, help="start and goal, default: 0")
    parser.add_argument("--seed", type=int, help="of the disturbances, default: 42")
    parser.add_argument("--set", dest="solver", type=option, action="append", default=[], metavar="NAME=VALUE",
                        help="solver option, see SolverConfig")
    parser.add_argument("--config", type=Path, help="start from this configuration, or repeat the run of this record")
    parser.add_argument("--output", type=Path, default=Path("."), help="folder of the results, default: this one")
    args = parser.parse_args(argv)

    name = scenario or args.scenario
    changes = {key: value for key in ("variant", "rollouts", "index", "seed") if (value := getattr(args, key)) is not None}
    try:
        if args.config:
            config = ExperimentConfig.load(args.config)
            if name and config.scenario != name:
                parser.error(f"{args.config} is for {config.scenario}, not {name}")
        elif name:
            config = ExperimentConfig(name)
        else:
            parser.error("give a scenario or --config")
        config = replace(config, **changes, solver={**config.solver, **dict(args.solver)})
        if config.scenario not in SCENARIOS:
            parser.error(f"unknown scenario {config.scenario!r}")
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    return config, args.output


def main(argv: Sequence[str] | None = None, scenario: str | None = None) -> int:
    config, output = parse(argv, scenario)
    try:
        plan(config, output)
    except PlanningError as error:
        print(error, file=sys.stderr)
        return 1
    if make_scenario(config).simulate_after_planning and config.rollouts:
        save_rollouts(config, output=output)
    return 0

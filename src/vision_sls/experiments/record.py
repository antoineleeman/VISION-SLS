"""Record of a run, stored next to its result: configuration, task, outcome, code, package versions and hardware."""

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from collections.abc import Mapping
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, requires, version
from pathlib import Path
from typing import Any

import numpy as np

from vision_sls.control import measured_step
from vision_sls.experiments.config import ExperimentConfig
from vision_sls.experiments.scenarios import DISTURBANCES, Scenario


def write_record(path: Path, config: ExperimentConfig, **outcome: Any) -> None:
    record = {
        "config": config.to_dict(),
        **outcome,
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code": code_version(),
        "packages": package_versions(),
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "hardware": hardware(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:  # in pieces: the weights of DINOv2 have several GB
        while piece := file.read(1 << 22):
            digest.update(piece)
    return digest.hexdigest()


def describe_task(scenario: Scenario, config: ExperimentConfig) -> dict[str, Any]:
    """What the scenario fixes in the code, and the configuration does not show."""
    m, sampler = scenario.model, DISTURBANCES[config.disturbance] if config.disturbance else scenario.sample
    return {
        "dt": m.dt, "horizon": scenario.N, "integrator": m.discretization_method,
        "observation_delay": 1 - measured_step(1),  # steps from the state to its measurement
        "start": np.ravel(scenario.x0).tolist(), "goal": None if scenario.xG is None else np.asarray(scenario.xG).tolist(),
        "obstacles": [{"center": np.ravel(center).tolist(), "radius": float(radius)} for center, radius in scenario.obstacles],
        "disturbance": next((name for name, sample in DISTURBANCES.items() if sample is sampler), None),
    }


def hardware() -> dict[str, Any]:
    """The computer, without its name."""
    cpu = ""
    try:
        if sys.platform == "darwin":
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        elif sys.platform == "linux":
            found = re.search(r"^model name\s*:\s*(.+)$", Path("/proc/cpuinfo").read_text(), flags=re.MULTILINE)
            cpu = found.group(1) if found else ""
    except OSError:
        pass
    torch = sys.modules.get("torch")  # not worth importing for this
    gpu = torch.cuda.get_device_name() if torch is not None and torch.cuda.is_available() else None
    return {"cpu": cpu or platform.processor(), "cores": os.cpu_count(), "gpu": gpu}


def code_version() -> Mapping[str, Any] | None:
    """Commit of the repository that the package runs from, None for an installed package."""

    def git(*command: str) -> str:
        folder = Path(__file__).parent
        return subprocess.run(["git", *command], cwd=folder, capture_output=True, text=True, check=True).stdout.strip()

    try:
        git("ls-files", "--error-unmatch", Path(__file__).name)  # a virtual environment may be inside another repository
        changed = git("diff", "--name-only", "HEAD").splitlines()
        return {"commit": git("rev-parse", "HEAD"), "modified": bool(changed), "modified_files": changed}
    except (OSError, subprocess.CalledProcessError):
        return None


def package_versions() -> dict[str, str]:
    """Of this package and all that it names as a dependency, also the optional ones."""
    versions = {}
    try:
        needed = [match.group() for text in requires("vision-sls") or () if (match := re.match(r"[\w.-]+", text))]
    except PackageNotFoundError:  # run from the sources, without installing them
        needed = ["casadi", "numpy", "scipy", "numba", "torch", "drake"]
    for name in dict.fromkeys(["vision-sls", *needed]):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            continue
    return versions

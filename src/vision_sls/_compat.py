"""Keep the import paths from before the vision_sls package working: solver, dyn, util, perception_utils."""

import sys
import warnings
from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec

OLD_PACKAGES = ("dyn", "perception_utils", "solver", "util")


class _AliasFinder(MetaPathFinder, Loader):
    """Resolve solver.x to the module vision_sls.solver.x itself, so that no class exists twice."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] not in OLD_PACKAGES or "." not in fullname:
            return None
        return ModuleSpec(fullname, self, origin=f"vision_sls.{fullname}")

    def create_module(self, spec):
        module = import_module(f"vision_sls.{spec.name}")
        spec.loader_state = module.__spec__  # the import system overwrites it
        return module

    def exec_module(self, module):
        module.__spec__ = module.__spec__.loader_state


def alias(name: str) -> None:
    """Make the old top-level package `name` point to vision_sls.`name`."""
    warnings.warn(f"'{name}' has moved to 'vision_sls.{name}'", DeprecationWarning, stacklevel=3)
    if not any(isinstance(finder, _AliasFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _AliasFinder())
    sys.modules[name] = import_module(f"vision_sls.{name}")

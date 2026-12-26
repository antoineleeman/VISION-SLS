"""A plan of the quadrotor in three dimensions, with its projection on a floor below it."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

FACES = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 3, 7, 4))  # bottom, top, -y, +y, +x, -x
CORNERS = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])

Range = tuple[float, float]


def cylinder(center: Sequence[float], radius: float, z: Range, points: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Its side, as a surface."""
    angles, heights = np.meshgrid(np.linspace(0, 2 * np.pi, points), np.linspace(*z, points))
    return center[0] + radius * np.cos(angles), center[1] + radius * np.sin(angles), heights


def box_faces(center: np.ndarray, half: np.ndarray) -> list[list[tuple[float, ...]]]:
    """The corners of each face of a box along the axes."""
    corners = [tuple(corner) for corner in np.asarray(center) + CORNERS * np.abs(half)]
    return [[corners[i] for i in face] for face in FACES]


def floor(z: Range) -> float:
    """The height of the projections: slightly below the data, so that they do not touch."""
    return z[0] - 0.02 * (z[1] - z[0])


def plot_3d_obstacles(obstacles: Sequence[tuple[Any, float]], z: Range, ax: Any, points: int = 40) -> Any:
    """Vertical cylinders, and their circles on the floor.

    :param obstacles: (centre, radius) each
    :param z: lowest and highest position of the plan
    :return: an entry for the legend
    """
    angles = np.linspace(0, 2 * np.pi, 200)
    for center, radius in obstacles:
        ax.plot_surface(*cylinder(center, radius, (z[0] + 0.1, z[1]), points), color="red", alpha=0.25, linewidth=0, shade=True,
                        zorder=0)
    ax.set_zlim(floor(z), z[1])
    for center, radius in obstacles:
        ax.plot(center[0] + radius * np.cos(angles), center[1] + radius * np.sin(angles), zs=floor(z), zdir="z", lw=1.6,
                alpha=0.9, color="r")
    return Line2D([0], [0], color="r", lw=1.6, label="Obstacle")


def plot_3d_rollout(states: np.ndarray, half: np.ndarray, color: str, label: str, x: Range, y: Range, z: Range, ax: Any,
                    rollouts: np.ndarray | None = None, every: int = 2, cost: float | None = None) -> tuple[Any, Any, Any]:
    """A plan, its tube as boxes, and rollouts, each with its projection on the floor.

    :param states: nominal states [nx, steps], the position first
    :param half: half the size of the boxes, [steps, 3]
    :param x: range of the axis, the same for y and z
    :param rollouts: [runs, nx, steps]
    :param every: steps between the boxes on the floor
    :param cost: of the plan, for the legend
    :return: entries for the legend: the plan, its tube, and a rollout or None
    """
    position, steps = states[:3], states.shape[1]
    paths = [] if rollouts is None else [rollout[:3, :steps + 1] for rollout in rollouts]
    ax.view_init(elev=38, azim=-120, roll=3)
    (line,) = ax.plot(*position, lw=2, color=color, label=f"{label} trajectory")
    line_rollout = None
    for path in paths:
        (line_rollout,) = ax.plot(*path, lw=2, color=color, linestyle="--", label=f"{label} rollouts")
    for center, size in zip(position.T, half, strict=False):
        if np.any(size != 0):
            ax.add_collection3d(Poly3DCollection(box_faces(center, size), facecolors=to_rgba(color, 0.18), edgecolors="none",
                                                 linewidths=0))

    ax.set_zlim(floor(z), z[1])
    ax.plot(*position[:2], zs=floor(z), zdir="z", lw=1.4, alpha=0.9, color=color)
    for path in paths:
        ax.plot(*path[:2], zs=floor(z), zdir="z", lw=1.4, alpha=0.9, color=color, linestyle="--")
    for center, size in zip(position.T[::max(1, every)], half[::max(1, every)], strict=False):
        if size[0] > 0 and size[1] > 0:
            corners = center[:2] + CORNERS[:4, :2] * size[:2]
            ax.add_collection3d(Poly3DCollection([[(*corner, floor(z)) for corner in corners]], facecolors=(0.4, 0.8, 0.4, 0.5),
                                                 edgecolors="none", zorder=4))

    ax.set(xlim=x, ylim=y, zlim=z)
    ax.set_xlabel("Position $p_x$ [m]", fontsize=14, labelpad=12)
    ax.set_ylabel("Position $p_y$ [m]", fontsize=14, labelpad=12)
    ax.set_zlabel("Position $p_z$ [m.]", fontsize=14, labelpad=18)
    name = f"{label} tubes" + ("" if cost is None else f" (cost={cost:.0f})")
    return line, Patch(facecolor=to_rgba(color, 0.25), edgecolor="none", label=name), line_rollout

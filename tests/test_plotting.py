"""What the figures share."""

import numpy as np
import pytest
from matplotlib import pyplot as plt

from vision_sls.plotting.scene3d import box_faces, plot_3d_obstacles, plot_3d_rollout
from vision_sls.plotting.trajectories import plot_rollouts_in_tube, plot_trajectory, plot_tube, tube_excess


@pytest.fixture(autouse=True)
def no_window():
    plt.switch_backend("Agg")
    yield
    plt.close("all")


CENTER = np.array([[0.0, 1, 2], [3, 3, 3]])
SIZE = np.array([[0.1, 0.1, 0.2], [0.5, 0.5, 0.5]])


def test_trajectory_and_its_tube_have_the_same_colours():
    ax = plot_tube(CENTER, SIZE, 0.5, plot_trajectory(CENTER, 0.5))
    for line, row in zip(ax.lines, CENTER, strict=True):
        np.testing.assert_allclose(line.get_data(), [[0, 0.5, 1], row])
    for line, area, row, size in zip(ax.lines, ax.collections, CENTER, SIZE, strict=True):
        np.testing.assert_allclose(area.get_facecolor()[0][:3], line.get_color()[:3])
        heights = area.get_paths()[0].vertices[:, 1]
        assert heights.min() == pytest.approx((row - size).min()) and heights.max() == pytest.approx((row + size).max())
    with pytest.raises(ValueError, match="shape"):
        plot_tube(CENTER, SIZE.T, 0.5)


def test_rollouts_that_leave_the_tube():
    inside = CENTER + 0.9 * SIZE * np.array([-1, 1])[:, None, None]
    assert tube_excess(CENTER, SIZE, inside) == pytest.approx(-0.01)
    outside = inside.copy()
    outside[1, 0, 2] = 2.5
    assert tube_excess(CENTER, SIZE, outside) == pytest.approx(0.3)
    assert len(plot_rollouts_in_tube(CENTER, SIZE, outside, 0.5).axes) == 2


def test_faces_of_a_box():
    faces = np.array(box_faces(np.array([1.0, 2, 3]), np.array([0.5, -1, 2])))
    assert faces.shape == (6, 4, 3)
    normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 1])
    assert sorted(np.abs(normals).max(axis=1)) == [2, 2, 4, 4, 8, 8], "the area of each side, twice"
    np.testing.assert_allclose([faces.min(axis=(0, 1)), faces.max(axis=(0, 1))], [[0.5, 1, 1], [1.5, 3, 5]])


def test_plan_in_three_dimensions():
    ax = plt.figure().add_subplot(projection="3d")
    states = np.vstack([np.linspace(0, 1, 5), np.zeros(5), np.linspace(0, 1, 5), np.zeros(5)])
    limits = (0, 1), (-1, 1), (0, 1)
    obstacle = plot_3d_obstacles([((0.5, 0.5), 0.1)], limits[2], ax)
    line, tube, rollout = plot_3d_rollout(states, np.full((5, 3), 0.1), "tab:green", "Ours", *limits, ax, states[None] + 0.01, cost=12.4)
    assert (obstacle.get_label(), line.get_label(), tube.get_label()) == ("Obstacle", "Ours trajectory", "Ours tubes (cost=12)")
    np.testing.assert_allclose(rollout.get_data_3d(), states[:3] + 0.01)
    assert plot_3d_rollout(states, np.zeros((5, 3)), "tab:blue", "CE", *limits, ax)[2] is None
    ax.figure.canvas.draw()

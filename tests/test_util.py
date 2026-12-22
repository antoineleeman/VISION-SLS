"""Minkowski sums of the tubes and the vectorisations of SLS."""

import numpy as np
from shapely.geometry import Point, Polygon

from vision_sls.util.minkowski_sum_ellipsoids import minkowski_sum_ellipsoids
from vision_sls.util.minkowski_sum_polygons import minkowski_sum_polygons
from vision_sls.util.SLS import SLS

RNG = np.random.default_rng(0)


def test_minkowski_sum_of_overlapping_squares():
    square1 = Polygon([(0, 0), (2, 0), (2, 2), (0, 2)])
    square2 = Polygon([(1, 1), (3, 1), (3, 3), (1, 3)])
    assert minkowski_sum_polygons(square1, square2).equals(Polygon([(1, 1), (5, 1), (5, 5), (1, 5)]))


def test_minkowski_sum_with_an_empty_or_flat_polygon_is_the_other_polygon():
    square = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    triangle = Polygon([(0, 0), (1, 0), (0.5, 1)])
    assert minkowski_sum_polygons(Polygon(), square).equals(square)
    assert minkowski_sum_polygons(Polygon([(0, 0), (1, 0), (0.5, 0)]), triangle).equals(triangle)


def test_two_unit_disks_sum_to_a_disk_of_radius_two():
    result, points = minkowski_sum_ellipsoids(np.array([np.eye(2), np.eye(2)]))
    assert points.shape[1] == 2
    assert result.contains(Point(1.95, 0)) and result.contains(Point(0, -1.95))
    assert not result.contains(Point(2.05, 0)) and not result.contains(Point(1.45, 1.45))
    np.testing.assert_allclose(result.area, 4 * np.pi, rtol=1e-2)


def test_sum_of_ellipsoids_adds_their_semi_axes():
    result, _ = minkowski_sum_ellipsoids(np.array([[[1, 0.], [0., 0.001]], [[0.001, 0], [0, 2]]]))
    assert result.contains(Point(0.9, 1.9)) and not result.contains(Point(1.1, 2.1))

    result, _ = minkowski_sum_ellipsoids(np.array([np.eye(2), np.eye(2), np.diag([1., 2.])]))
    assert result.contains(Point(2.5, 0)) and not result.contains(Point(3.5, 0))
    assert result.contains(Point(0, 3.5)) and not result.contains(Point(0, 4.5))


def test_degenerate_ellipsoids_are_segments_or_points():
    # segments of half-length 3 along x and 2 along y, a unit disk and two points: a rectangle with rounded corners
    shapes = np.array([np.zeros((2, 2)), np.diag([3, 1e-4]), np.diag([1e-4, 2]), np.eye(2), np.zeros((2, 2))])
    result, _ = minkowski_sum_ellipsoids(shapes)
    assert result.contains(Point(3.9, 0)) and result.contains(Point(0, 2.9)) and result.contains(Point(3.5, 2.5))
    assert not result.contains(Point(4.1, 0)) and not result.contains(Point(0, 3.1))
    assert not result.contains(Point(3.9, 2.9))  # the corner is rounded


def test_state_input_vectorization_round_trip():
    N, nx, nu = 3, 5, 2
    mat_x, mat_u = RNG.random((nx, N + 1)), RNG.random((nu, N))
    res_x, res_u = SLS.vector_to_state_input_matrix(SLS.state_input_matrix_to_vector(mat_x, mat_u), N, nx, nu)
    np.testing.assert_array_equal(res_x, mat_x)
    np.testing.assert_array_equal(res_u, mat_u)


def test_tensor3_vectorization_round_trip():
    tensor = RNG.random((3, 2, 4))
    np.testing.assert_array_equal(SLS.vector_to_tensor3(SLS.tensor3_to_vector(tensor), tensor.shape), tensor)


def test_matrix_vectorization_round_trip():
    mat = RNG.random((5, 3))
    np.testing.assert_array_equal(SLS.vector_to_matrix(SLS.matrix_to_vector(mat), 5, 3), mat)


def test_block_matrices_of_a_horizon():
    N, n = 3, 2
    blocks = [RNG.random((n, n)) for _ in range(N)]
    blk = SLS.convert_list_to_blk_matrix(blocks)
    assert blk.shape == (N * n, N * n)
    for k, block in enumerate(blocks):
        np.testing.assert_array_equal(blk[k * n:(k + 1) * n, k * n:(k + 1) * n], block)
    Z = SLS.get_block_downshift_matrix(N + 1, n)
    np.testing.assert_array_equal(Z, np.kron(np.eye(N + 1, k=-1), np.eye(n)))

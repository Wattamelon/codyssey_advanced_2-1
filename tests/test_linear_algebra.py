"""Unit tests for linear algebra algorithms."""

import unittest

import numpy as np

from src.linear_algebra import (
    apply_linear_transform,
    area_scale_metrics,
    power_iteration,
    rotation_matrix,
    scaling_matrix,
    shear_matrix,
    svd_reconstruct,
    svd_storage_stats,
    unit_circle,
    validate_power_iteration,
)


class MatrixTransformationTest(unittest.TestCase):
    """Verify matrices and determinant-to-area relationships."""

    def test_rotation_matrix_rotates_unit_x_to_unit_y(self) -> None:
        """A 90-degree rotation maps (1, 0) to (0, 1)."""

        transformed = apply_linear_transform(
            np.array([[1.0, 0.0]]), rotation_matrix(np.pi / 2.0)
        )
        np.testing.assert_allclose(transformed, [[0.0, 1.0]], atol=1e-12)

    def test_transform_area_ratios_match_determinants(self) -> None:
        """Rotation, scaling, and shear area ratios stay within 1%."""

        points = unit_circle(100)
        matrices = (
            rotation_matrix(np.pi / 4.0),
            scaling_matrix(2.0, 0.5),
            shear_matrix(1.0),
        )
        for matrix in matrices:
            with self.subTest(matrix=matrix):
                metrics = area_scale_metrics(points, matrix)
                self.assertLess(metrics["relative_error"], 0.01)

    def test_invalid_point_shape_is_rejected(self) -> None:
        """Transform input must contain 2D row points."""

        with self.assertRaises(ValueError):
            apply_linear_transform(np.ones((3, 3)), np.eye(2))


class PowerIterationTest(unittest.TestCase):
    """Verify the direct dominant-eigenpair implementation."""

    def test_mission_matrix_matches_numpy_within_five_percent(self) -> None:
        """The mission matrix's dominant eigenvalue matches validation."""

        matrix = np.array([[4.0, 1.0], [1.0, 3.0]])
        eigenvalue, eigenvector, iterations = power_iteration(matrix)
        validation = validate_power_iteration(matrix, eigenvalue, eigenvector)

        self.assertLess(validation["relative_value_error"], 0.05)
        self.assertLess(validation["residual_norm"], 1e-5)
        self.assertGreater(iterations, 0)
        self.assertAlmostEqual(np.linalg.norm(eigenvector), 1.0, places=12)

    def test_opposite_initial_sign_has_same_eigenvalue(self) -> None:
        """Eigenvector sign ambiguity does not change convergence."""

        matrix = np.diag([4.0, 2.0])
        positive = power_iteration(matrix, np.array([1.0, 1.0]))
        negative = power_iteration(matrix, np.array([-1.0, -1.0]))
        self.assertAlmostEqual(positive[0], negative[0], places=10)

    def test_zero_initial_vector_is_rejected(self) -> None:
        """A zero vector cannot define an iteration direction."""

        with self.assertRaises(ValueError):
            power_iteration(np.eye(2), np.zeros(2))


class SvdCompressionTest(unittest.TestCase):
    """Verify SVD reconstruction, rank capping, and storage accounting."""

    def setUp(self) -> None:
        """Create a deterministic grayscale matrix."""

        self.image = np.random.default_rng(42).random((8, 6))

    def test_reconstruction_preserves_shape_and_range(self) -> None:
        """A truncated reconstruction is a valid grayscale image."""

        reconstructed, effective_rank = svd_reconstruct(self.image, 3)
        self.assertEqual(reconstructed.shape, self.image.shape)
        self.assertEqual(effective_rank, 3)
        self.assertGreaterEqual(float(reconstructed.min()), 0.0)
        self.assertLessEqual(float(reconstructed.max()), 1.0)

    def test_rank_above_limit_becomes_full_rank(self) -> None:
        """Requested k=100 is capped to the matrix rank limit."""

        reconstructed, effective_rank = svd_reconstruct(self.image, 100)
        self.assertEqual(effective_rank, 6)
        np.testing.assert_allclose(reconstructed, self.image, atol=1e-12)

        stats = svd_storage_stats(self.image.shape, 100)
        self.assertEqual(stats["effective_rank"], 6.0)

    def test_invalid_rank_and_image_dimension_are_rejected(self) -> None:
        """SVD helpers reject invalid inputs clearly."""

        with self.assertRaises(ValueError):
            svd_reconstruct(self.image, 0)
        with self.assertRaises(ValueError):
            svd_reconstruct(np.ones((2, 2, 2)), 1)


if __name__ == "__main__":
    unittest.main()


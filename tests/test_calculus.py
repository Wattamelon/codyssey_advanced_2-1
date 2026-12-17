"""Unit tests for numerical differentiation and gradient visualization."""

import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.calculus import (
    central_difference,
    normalize_vectors,
    numerical_gradient,
    plot_gradient_field,
    quadratic_gradient,
)


class CentralDifferenceTest(unittest.TestCase):
    """Verify central-difference accuracy and validation."""

    def test_quadratic_at_three_matches_analytic_derivative(self) -> None:
        """The mission check is within its 1e-4 error tolerance."""

        result = central_difference(lambda value: value**2, 3.0)
        self.assertLess(abs(result - 6.0), 1e-4)

    def test_sine_derivative_matches_cosine(self) -> None:
        """A nonlinear smooth function is differentiated accurately."""

        point = np.pi / 4.0
        result = central_difference(np.sin, point)
        self.assertAlmostEqual(result, np.cos(point), places=8)

    def test_non_positive_or_non_finite_step_is_rejected(self) -> None:
        """Invalid central-difference spacing raises a clear error."""

        for step in (0.0, -1e-5, np.inf):
            with self.subTest(step=step):
                with self.assertRaises(ValueError):
                    central_difference(lambda value: value**2, 1.0, step)


class NumericalGradientTest(unittest.TestCase):
    """Verify multivariable gradients and zero-vector normalization."""

    def test_two_variable_quadratic_gradient(self) -> None:
        """Numerical partial derivatives match (2x, 2y)."""

        point = np.array([1.5, -2.0])
        result = numerical_gradient(
            lambda values: float(values[0] ** 2 + values[1] ** 2), point
        )
        np.testing.assert_allclose(result, quadratic_gradient(point), atol=1e-8)

    def test_zero_vector_remains_zero_during_normalization(self) -> None:
        """The origin does not produce NaN gradient arrows."""

        vectors = np.array([[0.0, 0.0], [3.0, 4.0]])
        normalized = normalize_vectors(vectors)
        np.testing.assert_array_equal(normalized[0], [0.0, 0.0])
        np.testing.assert_allclose(normalized[1], [0.6, 0.8])
        self.assertTrue(np.all(np.isfinite(normalized)))

    def test_invalid_point_shape_is_rejected(self) -> None:
        """A gradient point must be a non-empty one-dimensional vector."""

        with self.assertRaises(ValueError):
            numerical_gradient(lambda values: float(np.sum(values)), np.ones((2, 2)))


class GradientPlotTest(unittest.TestCase):
    """Verify headless creation and cleanup of the required PNG."""

    def test_gradient_plot_is_saved_and_closed(self) -> None:
        """The visualization is non-empty and leaves no open figure."""

        with tempfile.TemporaryDirectory() as temporary_dir:
            path = plot_gradient_field(temporary_dir, grid_size=80)

            self.assertEqual(path, Path(temporary_dir).resolve() / "calculus_gradient.png")
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 0)
            self.assertEqual(plt.get_fignums(), [])


if __name__ == "__main__":
    unittest.main()


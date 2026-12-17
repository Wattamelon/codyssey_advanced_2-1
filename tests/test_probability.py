"""Unit tests for probability distributions and stable Softmax."""

import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.probability import (
    bernoulli_pmf,
    normal_pdf,
    plot_probability_distributions,
    softmax,
)


class NormalPdfTest(unittest.TestCase):
    """Verify normal-density properties and parameter validation."""

    def test_pdf_is_nonnegative_and_symmetric_about_mean(self) -> None:
        """Equidistant points around the mean have equal nonnegative density."""

        offsets = np.array([0.0, 0.5, 1.5, 3.0])
        right = np.asarray(normal_pdf(2.0 + offsets, 2.0, 0.5))
        left = np.asarray(normal_pdf(2.0 - offsets, 2.0, 0.5))
        self.assertTrue(np.all(right >= 0.0))
        np.testing.assert_allclose(right, left, atol=1e-14)

    def test_pdf_integrates_to_approximately_one(self) -> None:
        """A wide numerical interval captures nearly all normal mass."""

        x_values = np.linspace(-8.0, 8.0, 20_001)
        density = np.asarray(normal_pdf(x_values))
        integral = np.trapz(density, x_values)
        self.assertAlmostEqual(float(integral), 1.0, places=6)

    def test_invalid_standard_deviation_is_rejected(self) -> None:
        """Sigma must be positive and finite."""

        for sigma in (0.0, -1.0, np.inf):
            with self.subTest(sigma=sigma):
                with self.assertRaises(ValueError):
                    normal_pdf(np.array([0.0]), standard_deviation=sigma)


class BernoulliPmfTest(unittest.TestCase):
    """Verify Bernoulli mass normalization and validation."""

    def test_pmf_sums_to_one(self) -> None:
        """Masses at outcomes zero and one form a probability distribution."""

        for probability in (0.0, 0.3, 0.7, 1.0):
            masses = np.asarray(bernoulli_pmf(np.array([0, 1]), probability))
            self.assertAlmostEqual(float(np.sum(masses)), 1.0, places=15)

    def test_invalid_probability_and_outcome_are_rejected(self) -> None:
        """The PMF rejects invalid p values and non-binary outcomes."""

        with self.assertRaises(ValueError):
            bernoulli_pmf(np.array([0, 1]), 1.1)
        with self.assertRaises(ValueError):
            bernoulli_pmf(np.array([0, 2]), 0.5)


class SoftmaxTest(unittest.TestCase):
    """Verify stable probabilities for ordinary and extreme logits."""

    def test_extreme_logits_are_finite_and_sum_to_one(self) -> None:
        """Max shifting prevents exponential overflow."""

        probabilities = softmax(np.array([1000.0, 1001.0, 999.0]))
        self.assertTrue(np.all(np.isfinite(probabilities)))
        self.assertTrue(np.all(probabilities >= 0.0))
        self.assertLess(abs(float(np.sum(probabilities)) - 1.0), 1e-6)

    def test_softmax_is_invariant_to_a_common_shift(self) -> None:
        """Adding a constant to every logit does not change probabilities."""

        logits = np.array([-2.0, 0.0, 3.0])
        np.testing.assert_allclose(softmax(logits), softmax(logits + 10_000.0))

    def test_batch_axis_normalizes_each_row(self) -> None:
        """Axis-aware Softmax normalizes independent samples."""

        logits = np.array([[1.0, 2.0], [1000.0, 999.0]])
        probabilities = softmax(logits, axis=1)
        np.testing.assert_allclose(np.sum(probabilities, axis=1), [1.0, 1.0])


class ProbabilityPlotTest(unittest.TestCase):
    """Verify headless distribution Figure creation and cleanup."""

    def test_distribution_plot_is_saved_and_closed(self) -> None:
        """The required PNG is non-empty and leaves no open figures."""

        with tempfile.TemporaryDirectory() as temporary_dir:
            path = plot_probability_distributions(temporary_dir)
            self.assertEqual(
                path, Path(temporary_dir).resolve() / "probability_distributions.png"
            )
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 0)
            self.assertEqual(plt.get_fignums(), [])


if __name__ == "__main__":
    unittest.main()


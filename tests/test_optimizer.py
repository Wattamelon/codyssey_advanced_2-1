"""Unit tests for Vanilla GD, Momentum, and convergence behavior."""

import unittest

import numpy as np

from src.optimizer import (
    Momentum,
    VanillaGD,
    run_optimization,
    sphere_gradient,
    sphere_objective,
)


class OptimizerUpdateTest(unittest.TestCase):
    """Verify individual updates, state handling, and validation."""

    def test_vanilla_update(self) -> None:
        """Vanilla GD subtracts learning-rate-scaled gradients."""

        result = VanillaGD(0.1).update(
            np.array([1.0, -1.0]), np.array([2.0, -2.0])
        )
        np.testing.assert_allclose(result, [0.8, -0.8])

    def test_momentum_accumulates_and_resets_velocity(self) -> None:
        """Momentum state affects later steps and can be cleared."""

        optimizer = Momentum(0.1, beta=0.9)
        first = optimizer.update(np.array([1.0, -1.0]), np.array([2.0, -2.0]))
        second = optimizer.update(first, np.array([2.0, -2.0]))
        np.testing.assert_allclose(first, [0.8, -0.8])
        np.testing.assert_allclose(second, [0.42, -0.42])
        self.assertIsNotNone(optimizer.velocity)

        optimizer.reset()
        self.assertIsNone(optimizer.velocity)
        restarted = optimizer.update(first, np.array([2.0, -2.0]))
        np.testing.assert_allclose(restarted, [0.6, -0.6])

    def test_invalid_hyperparameters_are_rejected(self) -> None:
        """Learning rates and beta values must lie in valid ranges."""

        for learning_rate in (0.0, -0.1, np.inf):
            with self.subTest(learning_rate=learning_rate):
                with self.assertRaises(ValueError):
                    VanillaGD(learning_rate)
        for beta in (-0.1, 1.0, np.inf):
            with self.subTest(beta=beta):
                with self.assertRaises(ValueError):
                    Momentum(0.1, beta)

    def test_mismatched_update_shapes_are_rejected(self) -> None:
        """An update cannot silently broadcast a gradient."""

        with self.assertRaises(ValueError):
            VanillaGD(0.1).update(np.ones(2), np.ones(3))


class OptimizationBehaviorTest(unittest.TestCase):
    """Verify sphere convergence and exact learning-rate boundaries."""

    def test_sphere_converges_within_required_radius(self) -> None:
        """Vanilla GD with lr=0.1 reaches radius 0.1 in 100 steps."""

        history = run_optimization(
            sphere_objective,
            sphere_gradient,
            np.array([5.0, 5.0]),
            VanillaGD(0.1),
            100,
        )
        self.assertEqual(history["positions"].shape, (101, 2))
        self.assertEqual(history["losses"].shape, (101,))
        self.assertLess(np.linalg.norm(history["positions"][-1]), 0.1)

    def test_learning_rate_half_converges_in_one_step(self) -> None:
        """For the sphere, lr=0.5 multiplies every coordinate by zero."""

        history = run_optimization(
            sphere_objective,
            sphere_gradient,
            np.array([5.0, 5.0]),
            VanillaGD(0.5),
            3,
        )
        np.testing.assert_allclose(history["positions"][1:], 0.0)

    def test_learning_rate_one_oscillates_and_above_one_diverges(self) -> None:
        """The exact stability boundary follows multiplier 1-2*lr."""

        initial = np.array([5.0, 5.0])
        oscillating = run_optimization(
            sphere_objective, sphere_gradient, initial, VanillaGD(1.0), 4
        )
        np.testing.assert_allclose(oscillating["positions"][1], -initial)
        np.testing.assert_allclose(oscillating["positions"][2], initial)

        diverging = run_optimization(
            sphere_objective, sphere_gradient, initial, VanillaGD(1.1), 4
        )
        self.assertGreater(
            np.linalg.norm(diverging["positions"][-1]), np.linalg.norm(initial)
        )


if __name__ == "__main__":
    unittest.main()


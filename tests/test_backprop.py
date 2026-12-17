"""Unit tests for the two-layer network's manual backpropagation."""

import unittest

import numpy as np

from src.backprop import (
    backward_pass,
    binary_cross_entropy,
    forward_pass,
    gradient_check,
    sigmoid,
)


class BackpropagationTest(unittest.TestCase):
    """Verify mission checkpoints, shapes, and independent gradients."""

    def setUp(self) -> None:
        """Create the fixed mission example."""

        self.x_values = np.array([1.0, 0.0])
        self.weights_one = np.array([[0.1, 0.2], [0.3, 0.4]])
        self.bias_one = np.array([0.0, 0.0])
        self.weights_two = np.array([0.5, 0.6])
        self.bias_two = 0.0
        self.target = 1.0

    def test_forward_checkpoints_and_shapes(self) -> None:
        """The forward pass matches the fixed example to four decimals."""

        cache = forward_pass(
            self.x_values,
            self.weights_one,
            self.bias_one,
            self.weights_two,
            self.bias_two,
        )
        np.testing.assert_array_equal(cache["z1"].shape, (2,))
        np.testing.assert_array_equal(cache["a1"].shape, (2,))
        np.testing.assert_allclose(cache["z1"], [0.1, 0.3], atol=1e-12)
        np.testing.assert_allclose(cache["a1"], [0.5250, 0.5744], atol=5e-5)
        self.assertAlmostEqual(float(cache["z2"]), 0.6072, places=4)
        self.assertAlmostEqual(float(cache["y_pred"]), 0.6473, places=4)

    def test_backward_checkpoints_and_shapes(self) -> None:
        """Chain-rule gradients match correct four-decimal checkpoints."""

        cache = forward_pass(
            self.x_values,
            self.weights_one,
            self.bias_one,
            self.weights_two,
            self.bias_two,
        )
        gradients = backward_pass(cache, self.target)
        self.assertAlmostEqual(float(gradients["dL_dz2"]), -0.3527, places=4)
        np.testing.assert_allclose(
            gradients["dL_dW2"], [-0.1852, -0.2026], atol=5e-5
        )
        np.testing.assert_allclose(
            gradients["dL_dz1"], [-0.0440, -0.0517], atol=5e-5
        )
        self.assertEqual(np.asarray(gradients["dL_dW1"]).shape, (2, 2))
        self.assertEqual(np.asarray(gradients["dL_db1"]).shape, (2,))

    def test_gradient_check_has_small_error(self) -> None:
        """Finite differences independently confirm W1 and W2 gradients."""

        errors = gradient_check(
            self.x_values,
            self.weights_one,
            self.bias_one,
            self.weights_two,
            self.bias_two,
            self.target,
        )
        self.assertLess(errors["W1_max_absolute_error"], 1e-7)
        self.assertLess(errors["W2_max_absolute_error"], 1e-7)

    def test_extreme_sigmoid_inputs_remain_finite(self) -> None:
        """The stable sigmoid avoids overflow at extreme logits."""

        result = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
        self.assertTrue(np.all(np.isfinite(result)))
        np.testing.assert_allclose(result, [0.0, 0.5, 1.0], atol=1e-15)

    def test_bce_clips_boundary_probabilities(self) -> None:
        """BCE remains finite at prediction boundaries."""

        self.assertTrue(np.isfinite(binary_cross_entropy(0.0, 1.0)))
        self.assertTrue(np.isfinite(binary_cross_entropy(1.0, 0.0)))

    def test_invalid_network_shapes_are_rejected(self) -> None:
        """Incompatible layer shapes fail before matrix multiplication."""

        with self.assertRaises(ValueError):
            forward_pass(
                self.x_values,
                np.ones((2, 3)),
                self.bias_one,
                self.weights_two,
                self.bias_two,
            )


if __name__ == "__main__":
    unittest.main()


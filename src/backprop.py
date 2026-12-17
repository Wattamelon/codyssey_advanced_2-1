"""NumPy-only forward and backward propagation for a two-layer network."""

from typing import Callable, Dict, Tuple

import numpy as np


Array = np.ndarray


def sigmoid(values: Array) -> Array:
    """Compute the sigmoid function with a numerically stable formulation."""

    inputs = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(inputs)):
        raise ValueError("sigmoid input must contain only finite values")

    result = np.empty_like(inputs, dtype=float)
    non_negative = inputs >= 0.0
    result[non_negative] = 1.0 / (1.0 + np.exp(-inputs[non_negative]))
    negative_exponential = np.exp(inputs[~non_negative])
    result[~non_negative] = negative_exponential / (1.0 + negative_exponential)
    return result


def binary_cross_entropy(
    prediction: float,
    target: float,
    epsilon: float = 1e-12,
) -> float:
    """Return numerically stable binary cross-entropy for one observation."""

    predicted_value = float(prediction)
    target_value = float(target)
    if not np.isfinite(predicted_value) or not 0.0 <= predicted_value <= 1.0:
        raise ValueError("prediction must be a finite probability in [0, 1]")
    if not np.isfinite(target_value) or not 0.0 <= target_value <= 1.0:
        raise ValueError("target must be a finite value in [0, 1]")
    if not np.isfinite(epsilon) or not 0.0 < epsilon < 0.5:
        raise ValueError("epsilon must be finite and between 0 and 0.5")

    clipped_prediction = np.clip(predicted_value, epsilon, 1.0 - epsilon)
    return float(
        -target_value * np.log(clipped_prediction)
        - (1.0 - target_value) * np.log(1.0 - clipped_prediction)
    )


def _validate_network_inputs(
    x_values: Array,
    weights_one: Array,
    bias_one: Array,
    weights_two: Array,
    bias_two: float,
) -> Tuple[Array, Array, Array, Array, float]:
    """Validate and normalize parameters for a one-hidden-layer network."""

    x_array = np.asarray(x_values, dtype=float)
    w1_array = np.asarray(weights_one, dtype=float)
    b1_array = np.asarray(bias_one, dtype=float)
    w2_array = np.asarray(weights_two, dtype=float)
    b2_value = float(bias_two)

    if x_array.ndim != 1 or x_array.size == 0:
        raise ValueError("x_values must be a non-empty one-dimensional array")
    if w1_array.ndim != 2 or w1_array.shape[1] != x_array.size:
        raise ValueError("weights_one must have shape (hidden_size, input_size)")
    hidden_size = w1_array.shape[0]
    if hidden_size == 0 or b1_array.shape != (hidden_size,):
        raise ValueError("bias_one must match the hidden dimension")
    if w2_array.shape != (hidden_size,):
        raise ValueError("weights_two must match the hidden dimension")

    arrays = (x_array, w1_array, b1_array, w2_array)
    if not all(np.all(np.isfinite(array)) for array in arrays) or not np.isfinite(b2_value):
        raise ValueError("network inputs must contain only finite values")
    return x_array, w1_array, b1_array, w2_array, b2_value


def forward_pass(
    x_values: Array,
    weights_one: Array,
    bias_one: Array,
    weights_two: Array,
    bias_two: float,
) -> Dict[str, object]:
    """Run the two-layer network's forward pass and return its checkpoints.

    The convention is ``z1 = W1 @ x + b1``, ``a1 = sigmoid(z1)``,
    ``z2 = W2 @ a1 + b2``, and ``y_pred = sigmoid(z2)``.
    """

    x_array, w1_array, b1_array, w2_array, b2_value = _validate_network_inputs(
        x_values, weights_one, bias_one, weights_two, bias_two
    )
    z1 = w1_array @ x_array + b1_array
    a1 = sigmoid(z1)
    z2 = float(w2_array @ a1 + b2_value)
    y_pred = float(sigmoid(np.asarray(z2)))
    return {
        "x": x_array,
        "W1": w1_array,
        "b1": b1_array,
        "W2": w2_array,
        "b2": b2_value,
        "z1": z1,
        "a1": a1,
        "z2": z2,
        "y_pred": y_pred,
    }


def backward_pass(cache: Dict[str, object], target: float) -> Dict[str, object]:
    """Apply the chain rule to all parameters of the two-layer network."""

    target_value = float(target)
    if not np.isfinite(target_value) or not 0.0 <= target_value <= 1.0:
        raise ValueError("target must be a finite value in [0, 1]")

    required_keys = {"x", "W1", "a1", "W2", "y_pred"}
    if not required_keys.issubset(cache):
        raise ValueError("cache is missing forward-pass values")
    x_array = np.asarray(cache["x"], dtype=float)
    a1 = np.asarray(cache["a1"], dtype=float)
    w2_array = np.asarray(cache["W2"], dtype=float)
    y_pred = float(cache["y_pred"])
    if not 0.0 < y_pred < 1.0:
        raise ValueError("cached y_pred must be strictly between 0 and 1")

    # BCE derivative followed by sigmoid derivative.
    d_loss_d_y_pred = -(target_value / y_pred) + (1.0 - target_value) / (1.0 - y_pred)
    d_loss_d_z2 = y_pred - target_value
    d_loss_d_w2 = d_loss_d_z2 * a1
    d_loss_d_b2 = d_loss_d_z2
    d_loss_d_a1 = d_loss_d_z2 * w2_array
    d_loss_d_z1 = d_loss_d_a1 * a1 * (1.0 - a1)
    d_loss_d_w1 = np.outer(d_loss_d_z1, x_array)
    d_loss_d_b1 = d_loss_d_z1.copy()
    return {
        "dL_dy_pred": float(d_loss_d_y_pred),
        "dL_dz2": float(d_loss_d_z2),
        "dL_dW2": d_loss_d_w2,
        "dL_db2": float(d_loss_d_b2),
        "dL_da1": d_loss_d_a1,
        "dL_dz1": d_loss_d_z1,
        "dL_dW1": d_loss_d_w1,
        "dL_db1": d_loss_d_b1,
    }


def finite_difference_gradient(
    parameter: Array,
    loss_function: Callable[[Array], float],
    step: float = 1e-6,
) -> Array:
    """Estimate a parameter tensor's loss gradient with central differences."""

    if not callable(loss_function):
        raise TypeError("loss_function must be callable")
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("step must be a positive finite number")
    values = np.asarray(parameter, dtype=float)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("parameter must be non-empty and finite")

    gradient = np.empty_like(values)
    for index in np.ndindex(values.shape):
        forward_values = values.copy()
        backward_values = values.copy()
        forward_values[index] += step
        backward_values[index] -= step
        forward_loss = float(loss_function(forward_values))
        backward_loss = float(loss_function(backward_values))
        if not np.all(np.isfinite([forward_loss, backward_loss])):
            raise ValueError("loss_function must return finite scalar values")
        gradient[index] = (forward_loss - backward_loss) / (2.0 * step)
    return gradient


def gradient_check(
    x_values: Array,
    weights_one: Array,
    bias_one: Array,
    weights_two: Array,
    bias_two: float,
    target: float,
    step: float = 1e-6,
) -> Dict[str, float]:
    """Compare analytic W1/W2 gradients with finite-difference estimates."""

    cache = forward_pass(x_values, weights_one, bias_one, weights_two, bias_two)
    analytic = backward_pass(cache, target)

    def loss_for_w1(candidate: Array) -> float:
        """Return BCE after replacing only the first-layer weights."""

        candidate_cache = forward_pass(
            x_values, candidate, bias_one, weights_two, bias_two
        )
        return binary_cross_entropy(float(candidate_cache["y_pred"]), target)

    def loss_for_w2(candidate: Array) -> float:
        """Return BCE after replacing only the second-layer weights."""

        candidate_cache = forward_pass(
            x_values, weights_one, bias_one, candidate, bias_two
        )
        return binary_cross_entropy(float(candidate_cache["y_pred"]), target)

    numerical_w1 = finite_difference_gradient(weights_one, loss_for_w1, step)
    numerical_w2 = finite_difference_gradient(weights_two, loss_for_w2, step)
    w1_error = float(np.max(np.abs(numerical_w1 - np.asarray(analytic["dL_dW1"]))))
    w2_error = float(np.max(np.abs(numerical_w2 - np.asarray(analytic["dL_dW2"]))))
    return {"W1_max_absolute_error": w1_error, "W2_max_absolute_error": w2_error}


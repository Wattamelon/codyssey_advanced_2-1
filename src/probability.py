"""Probability distributions and stable transformations for the mission."""

from pathlib import Path
from typing import Dict, Optional, Union

import matplotlib.pyplot as plt
import numpy as np

from src.plotting import save_figure


Array = np.ndarray
PathLike = Union[str, Path]


def normal_pdf(
    values: Array,
    mean: float = 0.0,
    standard_deviation: float = 1.0,
) -> Union[float, Array]:
    """Evaluate a normal probability density from its mathematical formula.

    The density is ``exp(-0.5*((x-mu)/sigma)^2) / (sigma*sqrt(2*pi))``.
    ``standard_deviation`` is sigma, not the variance.
    """

    x_values = np.asarray(values, dtype=float)
    mean_value = float(mean)
    sigma = float(standard_deviation)
    if x_values.size == 0 or not np.all(np.isfinite(x_values)):
        raise ValueError("values must be non-empty and finite")
    if not np.isfinite(mean_value):
        raise ValueError("mean must be finite")
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("standard_deviation must be positive and finite")

    standardized = (x_values - mean_value) / sigma
    density = np.exp(-0.5 * standardized**2) / (sigma * np.sqrt(2.0 * np.pi))
    return float(density) if density.ndim == 0 else density


def bernoulli_pmf(outcomes: Array, probability: float) -> Union[float, Array]:
    """Evaluate the Bernoulli PMF ``p^x * (1-p)^(1-x)`` for x in {0, 1}."""

    values = np.asarray(outcomes, dtype=float)
    probability_value = float(probability)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("outcomes must be non-empty and finite")
    if not np.all((values == 0.0) | (values == 1.0)):
        raise ValueError("Bernoulli outcomes must be either 0 or 1")
    if not np.isfinite(probability_value) or not 0.0 <= probability_value <= 1.0:
        raise ValueError("probability must be finite and in [0, 1]")

    masses = probability_value**values * (1.0 - probability_value) ** (1.0 - values)
    return float(masses) if masses.ndim == 0 else masses


def softmax(logits: Array, axis: int = -1) -> Array:
    """Convert logits to probabilities using a max-shifted stable Softmax.

    Subtracting the maximum does not change the output because the common
    exponential factor cancels, while it prevents overflow for large logits.
    """

    values = np.asarray(logits, dtype=float)
    if values.ndim == 0 or values.size == 0:
        raise ValueError("logits must be a non-empty array with at least one axis")
    if not np.all(np.isfinite(values)):
        raise ValueError("logits must contain only finite values")
    if isinstance(axis, bool) or not isinstance(axis, (int, np.integer)):
        raise ValueError("axis must be an integer")
    normalized_axis = int(axis)
    if normalized_axis < 0:
        normalized_axis += values.ndim
    if normalized_axis < 0 or normalized_axis >= values.ndim:
        raise ValueError("axis is out of bounds for logits")

    shifted = values - np.max(values, axis=normalized_axis, keepdims=True)
    exponentials = np.exp(shifted)
    normalizers = np.sum(exponentials, axis=normalized_axis, keepdims=True)
    probabilities = exponentials / normalizers
    if not np.all(np.isfinite(probabilities)):
        raise FloatingPointError("softmax produced non-finite probabilities")
    return probabilities


def plot_probability_distributions(output_dir: Optional[PathLike] = None) -> Path:
    """Plot two normal PDFs and two Bernoulli PMFs in one figure."""

    x_values = np.linspace(-4.0, 5.0, 700)
    standard_density = np.asarray(normal_pdf(x_values, 0.0, 1.0))
    shifted_density = np.asarray(normal_pdf(x_values, 2.0, 0.5))
    outcomes = np.array([0.0, 1.0])
    mass_point_three = np.asarray(bernoulli_pmf(outcomes, 0.3))
    mass_point_seven = np.asarray(bernoulli_pmf(outcomes, 0.7))

    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].plot(
        x_values,
        standard_density,
        linewidth=2.0,
        label="N(mu=0, sigma=1)",
    )
    axes[0].plot(
        x_values,
        shifted_density,
        linewidth=2.0,
        label="N(mu=2, sigma=0.5)",
    )
    axes[0].fill_between(x_values, standard_density, alpha=0.12)
    axes[0].fill_between(x_values, shifted_density, alpha=0.12)
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("Probability density")
    axes[0].set_title("Normal PDFs (sigma denotes standard deviation)")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    bar_width = 0.32
    axes[1].bar(
        outcomes - bar_width / 2.0,
        mass_point_three,
        width=bar_width,
        label="Bernoulli(p=0.3)",
        color="tab:blue",
    )
    axes[1].bar(
        outcomes + bar_width / 2.0,
        mass_point_seven,
        width=bar_width,
        label="Bernoulli(p=0.7)",
        color="tab:orange",
    )
    axes[1].set_xticks(outcomes)
    axes[1].set_ylim(0.0, 0.82)
    axes[1].set_xlabel("Outcome x")
    axes[1].set_ylabel("Probability mass")
    axes[1].set_title("Bernoulli PMFs")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend()
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.1f", padding=3)

    figure.suptitle("Probability Distributions Used by Common Loss Functions", fontsize=14)
    figure.tight_layout()
    return save_figure(figure, "probability_distributions.png", output_dir)


def run_probability_demo(output_dir: Optional[PathLike] = None) -> Dict[str, object]:
    """Generate the distribution figure and verify an extreme-logit Softmax."""

    logits = np.array([1000.0, 1001.0, 999.0])
    probabilities = softmax(logits)
    probability_sum = float(np.sum(probabilities))
    sum_error = abs(probability_sum - 1.0)
    if sum_error > 1e-6:
        raise AssertionError("softmax probability sum error exceeds 1e-6")
    figure_path = plot_probability_distributions(output_dir)
    return {
        "logits": logits,
        "probabilities": probabilities,
        "probability_sum": probability_sum,
        "sum_error": sum_error,
        "figure_path": figure_path,
    }


def _print_demo_summary(results: Dict[str, object]) -> None:
    """Print the stable Softmax check and generated figure path."""

    print("Extreme logits: {}".format(results["logits"]))
    print("Softmax probabilities: {}".format(results["probabilities"]))
    print(
        "Probability sum: {:.16f}, error from 1: {:.3e}".format(
            results["probability_sum"], results["sum_error"]
        )
    )
    print("Saved: {}".format(results["figure_path"]))


if __name__ == "__main__":
    _print_demo_summary(run_probability_demo())


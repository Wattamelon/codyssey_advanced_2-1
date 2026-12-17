"""Numerical differentiation and gradient visualizations for the mission."""

from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np

from src.plotting import save_figure


PathLike = Union[str, Path]
Array = np.ndarray
ScalarFunction = Callable[[float], float]
VectorFunction = Callable[[Array], float]


def _finite_scalar(value: object, name: str) -> float:
    """Convert a scalar-like value to a finite float."""

    array = np.asarray(value, dtype=float)
    if array.ndim != 0:
        raise ValueError("{} must be a scalar".format(name))
    result = float(array)
    if not np.isfinite(result):
        raise ValueError("{} must be finite".format(name))
    return result


def central_difference(
    function: ScalarFunction,
    x_value: float,
    step: float = 1e-5,
) -> float:
    """Approximate a scalar derivative with the central-difference formula.

    The approximation is
    ``f'(x) ~= (f(x + h) - f(x - h)) / (2*h)``.

    Args:
        function: Scalar function to differentiate.
        x_value: Point at which to estimate the derivative.
        step: Positive finite difference spacing ``h``.

    Returns:
        The numerical derivative at ``x_value``.

    Raises:
        TypeError: If ``function`` is not callable.
        ValueError: If an input or evaluated function value is invalid.
    """

    if not callable(function):
        raise TypeError("function must be callable")
    x_coordinate = _finite_scalar(x_value, "x_value")
    spacing = _finite_scalar(step, "step")
    if spacing <= 0.0:
        raise ValueError("step must be positive")

    forward_value = _finite_scalar(function(x_coordinate + spacing), "f(x + h)")
    backward_value = _finite_scalar(function(x_coordinate - spacing), "f(x - h)")
    return (forward_value - backward_value) / (2.0 * spacing)


def numerical_gradient(
    function: VectorFunction,
    point: Array,
    step: float = 1e-5,
) -> Array:
    """Estimate the gradient of a scalar function at an n-dimensional point.

    Each partial derivative uses a central difference while all other
    coordinates remain fixed.
    """

    if not callable(function):
        raise TypeError("function must be callable")
    coordinates = np.asarray(point, dtype=float)
    if coordinates.ndim != 1 or coordinates.size == 0:
        raise ValueError("point must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(coordinates)):
        raise ValueError("point must contain only finite values")
    spacing = _finite_scalar(step, "step")
    if spacing <= 0.0:
        raise ValueError("step must be positive")

    gradient = np.empty_like(coordinates, dtype=float)
    for index in range(coordinates.size):
        forward_point = coordinates.copy()
        backward_point = coordinates.copy()
        forward_point[index] += spacing
        backward_point[index] -= spacing
        forward_value = _finite_scalar(function(forward_point), "f(point + h)")
        backward_value = _finite_scalar(function(backward_point), "f(point - h)")
        gradient[index] = (forward_value - backward_value) / (2.0 * spacing)
    return gradient


def quadratic_surface(x_value: Array, y_value: Array) -> Array:
    """Evaluate the mission function ``f(x, y) = x^2 + y^2``."""

    return np.asarray(x_value) ** 2 + np.asarray(y_value) ** 2


def quadratic_gradient(points: Array) -> Array:
    """Return the analytic gradient ``(2x, 2y)`` for 2D row points."""

    coordinates = np.asarray(points, dtype=float)
    if coordinates.ndim < 1 or coordinates.shape[-1] != 2:
        raise ValueError("points must have a final dimension of size 2")
    if not np.all(np.isfinite(coordinates)):
        raise ValueError("points must contain only finite values")
    return 2.0 * coordinates


def normalize_vectors(vectors: Array) -> Array:
    """Normalize vectors along the last axis while preserving zero vectors."""

    values = np.asarray(vectors, dtype=float)
    if values.ndim < 1 or values.shape[-1] == 0:
        raise ValueError("vectors must have a non-empty final dimension")
    if not np.all(np.isfinite(values)):
        raise ValueError("vectors must contain only finite values")

    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    normalized = np.zeros_like(values)
    np.divide(values, norms, out=normalized, where=norms > np.finfo(float).eps)
    return normalized


def plot_gradient_field(
    output_dir: Optional[PathLike] = None,
    grid_limit: float = 4.0,
    grid_size: int = 201,
    sample_values: Sequence[float] = (-3.0, -1.5, 0.0, 1.5, 3.0),
) -> Path:
    """Plot contours of ``x^2+y^2`` with normalized gradient arrows.

    The arrow at the origin remains the zero vector. The annotation explains
    that the gradient is orthogonal to the tangent of every circular contour.
    """

    if not np.isfinite(grid_limit) or grid_limit <= 0.0:
        raise ValueError("grid_limit must be positive and finite")
    if grid_size < 20:
        raise ValueError("grid_size must be at least 20")
    samples = np.asarray(sample_values, dtype=float)
    if samples.ndim != 1 or samples.size == 0 or not np.all(np.isfinite(samples)):
        raise ValueError("sample_values must be a non-empty finite sequence")
    if np.any(np.abs(samples) > grid_limit):
        raise ValueError("sample_values must lie within the plotting grid")

    grid_coordinates = np.linspace(-grid_limit, grid_limit, grid_size)
    x_grid, y_grid = np.meshgrid(grid_coordinates, grid_coordinates)
    function_values = quadratic_surface(x_grid, y_grid)

    sample_x, sample_y = np.meshgrid(samples, samples)
    sample_points = np.stack((sample_x, sample_y), axis=-1)
    gradients = quadratic_gradient(sample_points)
    normalized_gradients = normalize_vectors(gradients)
    gradient_magnitudes = np.linalg.norm(gradients, axis=-1)

    figure, axis = plt.subplots(figsize=(8.2, 7.0))
    filled_contours = axis.contourf(
        x_grid,
        y_grid,
        function_values,
        levels=24,
        cmap="viridis",
        alpha=0.82,
    )
    line_contours = axis.contour(
        x_grid,
        y_grid,
        function_values,
        levels=12,
        colors="white",
        linewidths=0.65,
        alpha=0.8,
    )
    axis.clabel(line_contours, inline=True, fontsize=7, fmt="%.0f")
    arrows = axis.quiver(
        sample_x,
        sample_y,
        normalized_gradients[..., 0],
        normalized_gradients[..., 1],
        gradient_magnitudes,
        cmap="plasma",
        angles="xy",
        scale_units="xy",
        scale=1.25,
        width=0.009,
        edgecolor="black",
        linewidth=0.25,
    )

    function_colorbar = figure.colorbar(filled_contours, ax=axis, pad=0.02)
    function_colorbar.set_label("f(x, y) = x^2 + y^2")
    arrow_colorbar = figure.colorbar(arrows, ax=axis, pad=0.08)
    arrow_colorbar.set_label("Gradient magnitude")

    axis.scatter([0.0], [0.0], color="white", edgecolor="black", s=35, zorder=4)
    axis.annotate(
        "At the origin: gradient = (0, 0)",
        xy=(0.0, 0.0),
        xytext=(0.35, -0.65),
        color="white",
        fontsize=9,
        arrowprops={"arrowstyle": "->", "color": "white"},
    )
    axis.text(
        0.02,
        0.98,
        "Contour tangent t = (-2y, 2x)\n"
        "Gradient g = (2x, 2y)\n"
        "g dot t = 0  =>  gradient is perpendicular",
        transform=axis.transAxes,
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "0.7"},
    )
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlim(-grid_limit, grid_limit)
    axis.set_ylim(-grid_limit, grid_limit)
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    axis.set_title("Gradient Directions Are Normal to Level Curves")
    axis.grid(alpha=0.15)
    figure.tight_layout()
    return save_figure(figure, "calculus_gradient.png", output_dir)


def run_calculus_demo(output_dir: Optional[PathLike] = None) -> Dict[str, object]:
    """Run the required derivative check and save the gradient visualization."""

    numerical_derivative = central_difference(lambda value: value**2, 3.0)
    analytic_derivative = 6.0
    absolute_error = abs(numerical_derivative - analytic_derivative)
    if absolute_error > 1e-4:
        raise AssertionError("central-difference error exceeds 1e-4")

    check_point = np.array([1.5, -2.0])
    numerical_result = numerical_gradient(
        lambda point: float(point[0] ** 2 + point[1] ** 2),
        check_point,
    )
    analytic_result = quadratic_gradient(check_point)
    gradient_error = float(np.linalg.norm(numerical_result - analytic_result))
    figure_path = plot_gradient_field(output_dir)

    return {
        "numerical_derivative": numerical_derivative,
        "analytic_derivative": analytic_derivative,
        "absolute_error": absolute_error,
        "gradient_check_point": check_point,
        "numerical_gradient": numerical_result,
        "analytic_gradient": analytic_result,
        "gradient_error": gradient_error,
        "figure_path": figure_path,
    }


def _print_demo_summary(results: Dict[str, object]) -> None:
    """Print the numerical checks produced by ``run_calculus_demo``."""

    print(
        "f(x)=x^2 at x=3: numerical={:.10f}, analytic={:.1f}, error={:.3e}".format(
            results["numerical_derivative"],
            results["analytic_derivative"],
            results["absolute_error"],
        )
    )
    print(
        "2D gradient check at {}: numerical={}, analytic={}, error={:.3e}".format(
            results["gradient_check_point"],
            results["numerical_gradient"],
            results["analytic_gradient"],
            results["gradient_error"],
        )
    )
    print("Saved: {}".format(results["figure_path"]))


if __name__ == "__main__":
    _print_demo_summary(run_calculus_demo())


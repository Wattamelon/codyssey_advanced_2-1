"""Gradient-descent optimizers and convergence visualizations."""

from pathlib import Path
from typing import Callable, Dict, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np

from src.plotting import ensure_output_dir, save_figure


Array = np.ndarray
PathLike = Union[str, Path]
Objective = Callable[[Array], Union[float, Array]]
Gradient = Callable[[Array], Array]


def _validate_learning_rate(learning_rate: float) -> float:
    """Return a validated positive finite learning rate."""

    value = float(learning_rate)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("learning_rate must be positive and finite")
    return value


def _validate_update_inputs(parameters: Array, gradients: Array) -> Tuple[Array, Array]:
    """Validate one optimizer update and return floating-point arrays."""

    parameter_array = np.asarray(parameters, dtype=float)
    gradient_array = np.asarray(gradients, dtype=float)
    if parameter_array.size == 0:
        raise ValueError("parameters must not be empty")
    if parameter_array.shape != gradient_array.shape:
        raise ValueError("parameters and gradients must have the same shape")
    if not np.all(np.isfinite(parameter_array)) or not np.all(np.isfinite(gradient_array)):
        raise ValueError("parameters and gradients must contain only finite values")
    return parameter_array, gradient_array


class VanillaGD:
    """Vanilla gradient descent with update ``theta <- theta - lr*gradient``."""

    def __init__(self, learning_rate: float) -> None:
        """Initialize Vanilla GD with a positive learning rate."""

        self.learning_rate = _validate_learning_rate(learning_rate)

    def update(self, parameters: Array, gradients: Array) -> Array:
        """Return parameters after one gradient-descent update."""

        parameter_array, gradient_array = _validate_update_inputs(parameters, gradients)
        return parameter_array - self.learning_rate * gradient_array

    def reset(self) -> None:
        """Reset optimizer state; Vanilla GD has no persistent state."""


class Momentum:
    """Classical momentum optimizer with an explicit velocity state.

    The update is ``v <- beta*v - lr*gradient`` followed by
    ``theta <- theta + v``.
    """

    def __init__(self, learning_rate: float, beta: float = 0.9) -> None:
        """Initialize Momentum and validate its hyperparameters."""

        self.learning_rate = _validate_learning_rate(learning_rate)
        self.beta = float(beta)
        if not np.isfinite(self.beta) or not 0.0 <= self.beta < 1.0:
            raise ValueError("beta must be finite and in [0, 1)")
        self.velocity: Optional[Array] = None

    def update(self, parameters: Array, gradients: Array) -> Array:
        """Update velocity and return the next parameter tensor."""

        parameter_array, gradient_array = _validate_update_inputs(parameters, gradients)
        if self.velocity is None:
            self.velocity = np.zeros_like(parameter_array)
        elif self.velocity.shape != parameter_array.shape:
            raise ValueError("parameter shape changed; call reset before reuse")

        self.velocity = self.beta * self.velocity - self.learning_rate * gradient_array
        return parameter_array + self.velocity

    def reset(self) -> None:
        """Discard the velocity so a new run starts from rest."""

        self.velocity = None


Optimizer = Union[VanillaGD, Momentum]


def sphere_objective(positions: Array) -> Union[float, Array]:
    """Evaluate ``f(x, y) = x^2 + y^2`` for one or many 2D positions."""

    values = np.asarray(positions, dtype=float)
    if values.ndim == 0 or values.shape[-1] != 2:
        raise ValueError("positions must have a final dimension of size 2")
    if not np.all(np.isfinite(values)):
        raise ValueError("positions must contain only finite values")
    result = np.sum(values**2, axis=-1)
    return float(result) if result.ndim == 0 else result


def sphere_gradient(position: Array) -> Array:
    """Return the analytic gradient ``(2x, 2y)`` of the sphere objective."""

    values = np.asarray(position, dtype=float)
    if values.shape != (2,) or not np.all(np.isfinite(values)):
        raise ValueError("position must be a finite array with shape (2,)")
    return 2.0 * values


def ellipse_objective(positions: Array) -> Union[float, Array]:
    """Evaluate ``f(x, y) = x^2 + 10*y^2`` for 2D positions."""

    values = np.asarray(positions, dtype=float)
    if values.ndim == 0 or values.shape[-1] != 2:
        raise ValueError("positions must have a final dimension of size 2")
    if not np.all(np.isfinite(values)):
        raise ValueError("positions must contain only finite values")
    result = values[..., 0] ** 2 + 10.0 * values[..., 1] ** 2
    return float(result) if result.ndim == 0 else result


def ellipse_gradient(position: Array) -> Array:
    """Return the analytic gradient ``(2x, 20y)`` of the ellipse objective."""

    values = np.asarray(position, dtype=float)
    if values.shape != (2,) or not np.all(np.isfinite(values)):
        raise ValueError("position must be a finite array with shape (2,)")
    return np.array([2.0 * values[0], 20.0 * values[1]])


def run_optimization(
    objective: Objective,
    gradient: Gradient,
    initial_position: Array,
    optimizer: Optimizer,
    iterations: int,
    reset_optimizer: bool = True,
) -> Dict[str, Array]:
    """Run an optimizer and return complete position and loss histories.

    Histories include the initial state, so both arrays have
    ``iterations + 1`` entries.
    """

    if not callable(objective) or not callable(gradient):
        raise TypeError("objective and gradient must be callable")
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)):
        raise ValueError("iterations must be a positive integer")
    if iterations <= 0:
        raise ValueError("iterations must be a positive integer")
    if not isinstance(optimizer, (VanillaGD, Momentum)):
        raise TypeError("optimizer must be VanillaGD or Momentum")

    position = np.asarray(initial_position, dtype=float).copy()
    if position.ndim != 1 or position.size == 0 or not np.all(np.isfinite(position)):
        raise ValueError("initial_position must be a non-empty finite vector")
    if reset_optimizer:
        optimizer.reset()

    initial_loss = float(objective(position))
    if not np.isfinite(initial_loss):
        raise ValueError("objective must return a finite scalar")
    positions = [position.copy()]
    losses = [initial_loss]

    for _ in range(iterations):
        gradient_value = np.asarray(gradient(position), dtype=float)
        if gradient_value.shape != position.shape or not np.all(np.isfinite(gradient_value)):
            raise ValueError("gradient must return a finite array matching the position")
        position = optimizer.update(position, gradient_value)
        loss = float(objective(position))
        if not np.isfinite(loss):
            raise ValueError("optimization produced a non-finite loss")
        positions.append(position.copy())
        losses.append(loss)

    return {"positions": np.asarray(positions), "losses": np.asarray(losses)}


def plot_optimizer_comparison(
    objective: Objective,
    histories: Dict[str, Dict[str, Array]],
    title: str,
    filename: str,
    output_dir: Optional[PathLike] = None,
    axis_limit: float = 5.5,
) -> Path:
    """Plot optimizer paths on contours and their losses by iteration."""

    if not histories:
        raise ValueError("histories must not be empty")
    if not np.isfinite(axis_limit) or axis_limit <= 0.0:
        raise ValueError("axis_limit must be positive and finite")

    coordinates = np.linspace(-axis_limit, axis_limit, 260)
    x_grid, y_grid = np.meshgrid(coordinates, coordinates)
    grid_positions = np.stack((x_grid, y_grid), axis=-1)
    z_grid = np.asarray(objective(grid_positions), dtype=float)
    positive_maximum = float(np.max(z_grid))
    contour_levels = np.geomspace(0.05, positive_maximum, 20)

    figure, axes = plt.subplots(1, 2, figsize=(13, 5.3))
    axes[0].contour(
        x_grid,
        y_grid,
        z_grid,
        levels=contour_levels,
        cmap="viridis",
        linewidths=0.9,
    )
    colors = ("tab:blue", "tab:orange", "tab:green", "tab:red")
    for color, (name, history) in zip(colors, histories.items()):
        positions = np.asarray(history["positions"])
        losses = np.asarray(history["losses"])
        marker_interval = max(1, len(positions) // 12)
        axes[0].plot(
            positions[:, 0],
            positions[:, 1],
            linestyle="--",
            marker="o",
            markevery=marker_interval,
            markersize=3.5,
            linewidth=1.4,
            color=color,
            label="{} (final={:.2e})".format(name, losses[-1]),
        )
        axes[0].scatter(*positions[0], color=color, marker="s", s=45, zorder=4)
        axes[0].scatter(*positions[-1], color=color, marker="*", s=90, zorder=4)
        axes[1].semilogy(
            np.arange(len(losses)),
            np.maximum(losses, np.finfo(float).tiny),
            color=color,
            linewidth=1.7,
            label=name,
        )

    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_xlim(-axis_limit, axis_limit)
    axes[0].set_ylim(-axis_limit, axis_limit)
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].set_title("Optimization paths (square=start, star=end)")
    axes[0].grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Objective value (log scale)")
    axes[1].set_title("Convergence history")
    axes[1].grid(alpha=0.3, which="both")
    axes[1].legend()
    figure.suptitle(title, fontsize=14)
    figure.tight_layout()
    return save_figure(figure, filename, output_dir)


def plot_learning_rate_behavior(
    histories: Dict[float, Dict[str, Array]],
    output_dir: Optional[PathLike] = None,
) -> Path:
    """Visualize convergence, oscillation, and divergence across learning rates."""

    if not histories:
        raise ValueError("histories must not be empty")
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    colors = ("tab:green", "tab:blue", "tab:red", "tab:purple")
    display_floor = 1e-6
    for color, (learning_rate, history) in zip(colors, sorted(histories.items())):
        positions = np.asarray(history["positions"])
        radii = np.linalg.norm(positions, axis=1)
        label = "lr={:g}, multiplier={:g}".format(learning_rate, 1.0 - 2.0 * learning_rate)
        axes[0].semilogy(
            np.arange(len(radii)),
            np.maximum(radii, display_floor),
            marker="o",
            markersize=3,
            color=color,
            label=label,
        )
        axes[1].plot(
            np.arange(len(positions)),
            positions[:, 0],
            marker="o",
            markersize=3,
            color=color,
            label="lr={:g}".format(learning_rate),
        )

    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Distance from origin (zero displayed at 1e-6)")
    axes[0].set_title("Radius behavior")
    axes[0].grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=8)
    axes[1].axhline(0.0, color="0.5", linewidth=0.8)
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("x coordinate")
    axes[1].set_title("Sign change and oscillation")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    axes[1].text(
        0.02,
        0.97,
        "x[t+1] = (1 - 2*lr)x[t]\n"
        "0 < lr < 1: stable\n"
        "lr=0.5: one-step convergence\n"
        "lr=1: constant-amplitude oscillation\n"
        "lr>1: divergence",
        transform=axes[1].transAxes,
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "0.75"},
    )
    figure.suptitle("Vanilla GD Learning-Rate Boundary on f(x,y)=x^2+y^2", fontsize=13)
    figure.tight_layout()
    return save_figure(figure, "optimizer_learning_rate_behavior.png", output_dir)


def run_optimizer_demo(output_dir: Optional[PathLike] = None) -> Dict[str, object]:
    """Run all required optimizer comparisons and save three figures."""

    destination = ensure_output_dir(output_dir)
    initial_position = np.array([5.0, 5.0])

    sphere_histories = {
        "Vanilla GD (lr=0.1)": run_optimization(
            sphere_objective,
            sphere_gradient,
            initial_position,
            VanillaGD(0.1),
            100,
        ),
        "Momentum (lr=0.1, beta=0.9)": run_optimization(
            sphere_objective,
            sphere_gradient,
            initial_position,
            Momentum(0.1, 0.9),
            100,
        ),
    }
    vanilla_final = sphere_histories["Vanilla GD (lr=0.1)"]["positions"][-1]
    if np.linalg.norm(vanilla_final) > 0.1:
        raise AssertionError("Vanilla GD did not reach radius 0.1 within 100 iterations")
    sphere_path = plot_optimizer_comparison(
        sphere_objective,
        sphere_histories,
        "Sphere: Vanilla GD and Momentum",
        "optimizer_sphere_comparison.png",
        destination,
    )

    learning_rate_histories = {
        learning_rate: run_optimization(
            sphere_objective,
            sphere_gradient,
            initial_position,
            VanillaGD(learning_rate),
            15,
        )
        for learning_rate in (0.5, 1.0, 1.1)
    }
    if not np.allclose(learning_rate_histories[0.5]["positions"][1:], 0.0):
        raise AssertionError("lr=0.5 should reach the origin in one update")
    if not np.allclose(
        np.linalg.norm(learning_rate_histories[1.0]["positions"], axis=1),
        np.linalg.norm(initial_position),
    ):
        raise AssertionError("lr=1.0 should oscillate with constant radius")
    if np.linalg.norm(learning_rate_histories[1.1]["positions"][-1]) <= np.linalg.norm(initial_position):
        raise AssertionError("lr=1.1 should diverge")
    learning_rate_path = plot_learning_rate_behavior(learning_rate_histories, destination)

    # lr=0.01 is stable for both curvature directions. Momentum accelerates
    # the shallow x direction while its y velocity causes visible oscillation.
    ellipse_histories = {
        "Vanilla GD (lr=0.01)": run_optimization(
            ellipse_objective,
            ellipse_gradient,
            initial_position,
            VanillaGD(0.01),
            100,
        ),
        "Momentum (lr=0.01, beta=0.9)": run_optimization(
            ellipse_objective,
            ellipse_gradient,
            initial_position,
            Momentum(0.01, 0.9),
            100,
        ),
    }
    ellipse_path = plot_optimizer_comparison(
        ellipse_objective,
        ellipse_histories,
        "Ellipse: Momentum Accelerates the Shallow Direction",
        "optimizer_ellipse_comparison.png",
        destination,
    )

    return {
        "sphere_histories": sphere_histories,
        "sphere_path": sphere_path,
        "learning_rate_histories": learning_rate_histories,
        "learning_rate_path": learning_rate_path,
        "ellipse_histories": ellipse_histories,
        "ellipse_path": ellipse_path,
    }


def _print_history_summary(name: str, history: Dict[str, Array]) -> None:
    """Print the final position, radius, and loss for one optimization run."""

    final_position = history["positions"][-1]
    final_loss = history["losses"][-1]
    print(
        "  {}: position={}, radius={:.6g}, loss={:.6g}".format(
            name,
            np.array2string(final_position, precision=6),
            np.linalg.norm(final_position),
            final_loss,
        )
    )


def _print_demo_summary(results: Dict[str, object]) -> None:
    """Print numerical outcomes from the three optimizer experiments."""

    print("Sphere after 100 iterations:")
    for name, history in results["sphere_histories"].items():
        _print_history_summary(name, history)
    print("Learning-rate boundary after 15 iterations:")
    for learning_rate, history in sorted(results["learning_rate_histories"].items()):
        _print_history_summary("lr={:g}".format(learning_rate), history)
    print("Ellipse after 100 iterations:")
    for name, history in results["ellipse_histories"].items():
        _print_history_summary(name, history)
    print("Saved:")
    for key in ("sphere_path", "learning_rate_path", "ellipse_path"):
        print("  {}".format(results[key]))


if __name__ == "__main__":
    _print_demo_summary(run_optimizer_demo())


"""Regenerate every required mission visualization from the repository root."""

import sys
from pathlib import Path
from typing import Dict, Iterable

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calculus import run_calculus_demo
from src.linear_algebra import run_linear_algebra_demo
from src.optimizer import run_optimizer_demo
from src.probability import run_probability_demo


OUTPUT_DIR = PROJECT_ROOT / "outputs"
ASSET_DIR = PROJECT_ROOT / "assets"
EXPECTED_OUTPUTS = (
    "linear_transformations.png",
    "power_iteration.png",
    "svd_compression.png",
    "calculus_gradient.png",
    "optimizer_sphere_comparison.png",
    "optimizer_learning_rate_behavior.png",
    "optimizer_ellipse_comparison.png",
    "probability_distributions.png",
)


def _assert_nonempty_files(paths: Iterable[Path]) -> None:
    """Raise an assertion error if any expected artifact is absent or empty."""

    for path in paths:
        if not path.is_file() or path.stat().st_size <= 0:
            raise AssertionError("required artifact is missing or empty: {}".format(path))


def _print_linear_algebra(results: Dict[str, object]) -> None:
    """Validate and print the linear-algebra experiment summary."""

    print("\n[1/4] Linear algebra")
    metrics = results["transformation_metrics"]
    for name, values in metrics.items():
        error = values["relative_error"]
        if error > 0.01:
            raise AssertionError("{} area error exceeds 1%".format(name))
        print(
            "  {:28s} |det|={:.6f}, area ratio={:.6f}, error={:.3%} [PASS]".format(
                name,
                values["determinant_scale"],
                values["observed_area_ratio"],
                error,
            )
        )

    validation = results["power_validation"]
    power_error = validation["relative_value_error"]
    if power_error > 0.05:
        raise AssertionError("Power Iteration error exceeds 5%")
    print(
        "  Power Iteration: lambda={:.8f}, iterations={}, error={:.3%} [PASS]".format(
            results["dominant_eigenvalue"],
            results["power_iterations"],
            power_error,
        )
    )
    for requested_rank, values in results["svd_stats"].items():
        print(
            "  SVD requested k={:3d}: effective k={:2.0f}, MSE={:.3e}".format(
                requested_rank,
                values["effective_rank"],
                values["mean_squared_error"],
            )
        )


def _print_calculus(results: Dict[str, object]) -> None:
    """Validate and print the numerical-differentiation summary."""

    print("\n[2/4] Calculus")
    error = float(results["absolute_error"])
    if error > 1e-4:
        raise AssertionError("central-difference error exceeds 1e-4")
    print(
        "  f'(3): numerical={:.10f}, analytic={:.1f}, error={:.3e} [PASS]".format(
            results["numerical_derivative"],
            results["analytic_derivative"],
            error,
        )
    )
    print("  2D gradient check error={:.3e} [PASS]".format(results["gradient_error"]))


def _print_optimizer(results: Dict[str, object]) -> None:
    """Validate and print optimizer comparisons and learning-rate behavior."""

    print("\n[3/4] Optimization")
    sphere_histories = results["sphere_histories"]
    for name, history in sphere_histories.items():
        position = history["positions"][-1]
        print(
            "  Sphere {:31s} final={}, radius={:.3e}, loss={:.3e}".format(
                name,
                np.array2string(position, precision=5),
                np.linalg.norm(position),
                history["losses"][-1],
            )
        )
    vanilla_history = sphere_histories["Vanilla GD (lr=0.1)"]
    if np.linalg.norm(vanilla_history["positions"][-1]) > 0.1:
        raise AssertionError("Vanilla GD did not reach the required radius")
    print("  Sphere Vanilla GD radius < 0.1 [PASS]")

    for learning_rate, history in sorted(results["learning_rate_histories"].items()):
        print(
            "  Boundary lr={:3.1f}: final radius={:.6g}, loss={:.6g}".format(
                learning_rate,
                np.linalg.norm(history["positions"][-1]),
                history["losses"][-1],
            )
        )
    for name, history in results["ellipse_histories"].items():
        print(
            "  Ellipse {:30s} final loss={:.6g}".format(
                name, history["losses"][-1]
            )
        )


def _print_probability(results: Dict[str, object]) -> None:
    """Validate and print the stable-Softmax summary."""

    print("\n[4/4] Probability and statistics")
    error = float(results["sum_error"])
    if error > 1e-6:
        raise AssertionError("Softmax probability-sum error exceeds 1e-6")
    print("  logits={}".format(results["logits"]))
    print("  softmax={}".format(results["probabilities"]))
    print(
        "  probability sum={:.16f}, error={:.3e} [PASS]".format(
            results["probability_sum"], error
        )
    )


def main() -> None:
    """Generate every required PNG and report numerical acceptance checks."""

    np.random.seed(42)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    print("Regenerating mission outputs with seed 42")

    linear_results = run_linear_algebra_demo(OUTPUT_DIR, ASSET_DIR)
    calculus_results = run_calculus_demo(OUTPUT_DIR)
    optimizer_results = run_optimizer_demo(OUTPUT_DIR)
    probability_results = run_probability_demo(OUTPUT_DIR)

    _print_linear_algebra(linear_results)
    _print_calculus(calculus_results)
    _print_optimizer(optimizer_results)
    _print_probability(probability_results)

    expected_paths = [OUTPUT_DIR / filename for filename in EXPECTED_OUTPUTS]
    _assert_nonempty_files(expected_paths)
    _assert_nonempty_files([ASSET_DIR / "sample_grayscale.png"])
    print("\nGenerated artifacts:")
    for path in expected_paths:
        print("  {} ({:,} bytes)".format(path.relative_to(PROJECT_ROOT), path.stat().st_size))
    print("  assets/sample_grayscale.png")
    print("\nAll required numerical checks and artifact checks passed.")


if __name__ == "__main__":
    main()


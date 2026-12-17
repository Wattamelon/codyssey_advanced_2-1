"""Linear algebra algorithms and visualizations for the AI math mission."""

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np

from src.plotting import PROJECT_ROOT, ensure_output_dir, save_figure


PathLike = Union[str, Path]
Array = np.ndarray
DEFAULT_SEED = 42


def rotation_matrix(angle_radians: float) -> Array:
    """Return the 2D counterclockwise rotation matrix for an angle.

    The matrix is ``[[cos(theta), -sin(theta)], [sin(theta), cos(theta)]]``.
    """

    if not np.isfinite(angle_radians):
        raise ValueError("angle_radians must be finite")
    cosine = np.cos(angle_radians)
    sine = np.sin(angle_radians)
    return np.array([[cosine, -sine], [sine, cosine]], dtype=float)


def scaling_matrix(scale_x: float, scale_y: float) -> Array:
    """Return a 2D scaling matrix with independent axis scale factors."""

    if not np.all(np.isfinite([scale_x, scale_y])):
        raise ValueError("scale factors must be finite")
    return np.array([[scale_x, 0.0], [0.0, scale_y]], dtype=float)


def shear_matrix(shear_factor: float) -> Array:
    """Return a horizontal 2D shear matrix ``[[1, k], [0, 1]]``."""

    if not np.isfinite(shear_factor):
        raise ValueError("shear_factor must be finite")
    return np.array([[1.0, shear_factor], [0.0, 1.0]], dtype=float)


def unit_circle(num_points: int = 100) -> Array:
    """Return equally spaced points on the unit circle as an ``(n, 2)`` array."""

    if num_points < 3:
        raise ValueError("num_points must be at least 3")
    theta = np.linspace(0.0, 2.0 * np.pi, num_points)
    return np.column_stack((np.cos(theta), np.sin(theta)))


def apply_linear_transform(points: Array, matrix: Array) -> Array:
    """Apply a 2-by-2 linear transformation to ``(n, 2)`` row points."""

    point_array = np.asarray(points, dtype=float)
    transform = np.asarray(matrix, dtype=float)
    if point_array.ndim != 2 or point_array.shape[1] != 2:
        raise ValueError("points must have shape (n, 2)")
    if point_array.shape[0] < 1 or not np.all(np.isfinite(point_array)):
        raise ValueError("points must be non-empty and finite")
    if transform.shape != (2, 2) or not np.all(np.isfinite(transform)):
        raise ValueError("matrix must be a finite 2-by-2 array")

    # For row-wise points, (A @ points.T).T is equivalent to points @ A.T.
    return point_array @ transform.T


def polygon_area(points: Array) -> float:
    """Calculate polygon area with the shoelace formula.

    The polygon is closed implicitly, so the first point need not be repeated.
    """

    vertices = np.asarray(points, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 2 or vertices.shape[0] < 3:
        raise ValueError("points must have shape (n, 2) with n >= 3")
    if not np.all(np.isfinite(vertices)):
        raise ValueError("points must contain only finite values")

    x_coordinates = vertices[:, 0]
    y_coordinates = vertices[:, 1]
    twice_signed_area = np.dot(x_coordinates, np.roll(y_coordinates, -1))
    twice_signed_area -= np.dot(y_coordinates, np.roll(x_coordinates, -1))
    return float(0.5 * abs(twice_signed_area))


def area_scale_metrics(points: Array, matrix: Array) -> Dict[str, float]:
    """Compare observed polygon area scaling with ``abs(det(A))``.

    Returns a dictionary containing the determinant scale, observed area ratio,
    and relative error. For a zero determinant, the error is reported as an
    absolute difference because a relative error is undefined.
    """

    original_area = polygon_area(points)
    if original_area <= np.finfo(float).eps:
        raise ValueError("the original polygon must have positive area")

    transform = np.asarray(matrix, dtype=float)
    transformed = apply_linear_transform(points, transform)
    transformed_area = polygon_area(transformed)
    determinant_scale = float(abs(np.linalg.det(transform)))
    observed_ratio = transformed_area / original_area
    if determinant_scale <= np.finfo(float).eps:
        relative_error = abs(observed_ratio - determinant_scale)
    else:
        relative_error = abs(observed_ratio - determinant_scale) / determinant_scale

    return {
        "determinant_scale": determinant_scale,
        "observed_area_ratio": observed_ratio,
        "relative_error": relative_error,
        "original_area": original_area,
        "transformed_area": transformed_area,
    }


def plot_linear_transformations(
    output_dir: Optional[PathLike] = None,
    rotation_degrees: float = 45.0,
    shear_factor: float = 1.0,
) -> Tuple[Path, Dict[str, Dict[str, float]]]:
    """Plot unit-circle rotation, scaling, and shear transformations."""

    points = unit_circle(100)
    transformations = {
        "Rotation {:g} degrees".format(rotation_degrees): rotation_matrix(
            np.deg2rad(rotation_degrees)
        ),
        "Scaling S(2, 0.5)": scaling_matrix(2.0, 0.5),
        "Horizontal shear Sh({:g})".format(shear_factor): shear_matrix(shear_factor),
    }
    metrics: Dict[str, Dict[str, float]] = {}
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    for axis, (title, matrix) in zip(axes, transformations.items()):
        transformed = apply_linear_transform(points, matrix)
        transform_metrics = area_scale_metrics(points, matrix)
        metrics[title] = transform_metrics

        axis.plot(points[:, 0], points[:, 1], color="tab:blue", label="Unit circle")
        axis.plot(
            transformed[:, 0],
            transformed[:, 1],
            color="tab:red",
            linewidth=2.0,
            label="Transformed",
        )
        axis.axhline(0.0, color="0.75", linewidth=0.8)
        axis.axvline(0.0, color="0.75", linewidth=0.8)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.set_title(title)
        axis.grid(alpha=0.25)
        axis.legend(loc="upper right", fontsize=8)
        axis.text(
            0.03,
            0.03,
            "|det(A)| = {:.4f}\narea ratio = {:.4f}\nerror = {:.3%}".format(
                transform_metrics["determinant_scale"],
                transform_metrics["observed_area_ratio"],
                transform_metrics["relative_error"],
            ),
            transform=axis.transAxes,
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "0.8"},
        )

    figure.suptitle("Geometric Meaning of 2D Linear Transformations", fontsize=14)
    figure.tight_layout()
    path = save_figure(figure, "linear_transformations.png", output_dir)
    return path, metrics


def power_iteration(
    matrix: Array,
    initial_vector: Optional[Array] = None,
    tolerance: float = 1e-6,
    max_iterations: int = 10_000,
) -> Tuple[float, Array, int]:
    """Estimate a matrix's dominant eigenpair with Power Iteration.

    The eigenvalue is calculated using the Rayleigh quotient
    ``lambda = (v.T @ A @ v) / (v.T @ v)``. Vector convergence treats ``v``
    and ``-v`` as the same eigenvector.
    """

    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2 or values.shape[0] != values.shape[1] or values.shape[0] == 0:
        raise ValueError("matrix must be a non-empty square array")
    if not np.all(np.isfinite(values)):
        raise ValueError("matrix must contain only finite values")
    if tolerance <= 0 or not np.isfinite(tolerance):
        raise ValueError("tolerance must be a positive finite number")
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")

    dimension = values.shape[0]
    if initial_vector is None:
        vector = np.random.default_rng(DEFAULT_SEED).normal(size=dimension)
    else:
        vector = np.asarray(initial_vector, dtype=float).copy()
        if vector.shape != (dimension,):
            raise ValueError("initial_vector must match the matrix dimension")
        if not np.all(np.isfinite(vector)):
            raise ValueError("initial_vector must contain only finite values")

    vector_norm = np.linalg.norm(vector)
    if vector_norm <= np.finfo(float).eps:
        raise ValueError("initial_vector must be non-zero")
    vector /= vector_norm

    for iteration in range(1, max_iterations + 1):
        multiplied = values @ vector
        multiplied_norm = np.linalg.norm(multiplied)
        if multiplied_norm <= np.finfo(float).eps:
            raise ValueError("iteration reached a zero vector; no dominant direction")
        next_vector = multiplied / multiplied_norm

        # Eigenvector signs are arbitrary, so measure both possible directions.
        direction_change = min(
            np.linalg.norm(next_vector - vector),
            np.linalg.norm(next_vector + vector),
        )
        vector = next_vector
        if direction_change < tolerance:
            eigenvalue = float(vector @ (values @ vector) / (vector @ vector))
            return eigenvalue, vector, iteration

    eigenvalue = float(vector @ (values @ vector) / (vector @ vector))
    return eigenvalue, vector, max_iterations


def validate_power_iteration(
    matrix: Array,
    estimated_value: float,
    estimated_vector: Array,
) -> Dict[str, float]:
    """Validate a Power Iteration result against ``numpy.linalg.eig``.

    This is the only function in the implementation that uses
    ``numpy.linalg.eig``; the Power Iteration algorithm itself is independent.
    """

    values = np.asarray(matrix, dtype=float)
    vector = np.asarray(estimated_vector, dtype=float)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("matrix must be square")
    if vector.shape != (values.shape[0],):
        raise ValueError("estimated_vector must match the matrix dimension")

    reference_values, reference_vectors = np.linalg.eig(values)
    dominant_index = int(np.argmax(np.abs(reference_values)))
    reference_value = float(np.real_if_close(reference_values[dominant_index]))
    reference_vector = np.asarray(
        np.real_if_close(reference_vectors[:, dominant_index]), dtype=float
    )
    reference_vector /= np.linalg.norm(reference_vector)
    normalized_estimate = vector / np.linalg.norm(vector)

    denominator = max(abs(reference_value), np.finfo(float).eps)
    relative_value_error = abs(estimated_value - reference_value) / denominator
    vector_error = min(
        np.linalg.norm(normalized_estimate - reference_vector),
        np.linalg.norm(normalized_estimate + reference_vector),
    )
    residual_norm = np.linalg.norm(values @ normalized_estimate - estimated_value * normalized_estimate)
    return {
        "reference_value": reference_value,
        "relative_value_error": float(relative_value_error),
        "vector_error": float(vector_error),
        "residual_norm": float(residual_norm),
    }


def plot_power_iteration_result(
    matrix: Array,
    estimated_value: float,
    estimated_vector: Array,
    iterations: int,
    output_dir: Optional[PathLike] = None,
) -> Tuple[Path, Dict[str, float]]:
    """Visualize a Power Iteration eigenpair and its NumPy validation."""

    validation = validate_power_iteration(matrix, estimated_value, estimated_vector)
    reference_value = validation["reference_value"]

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    bars = axes[0].bar(
        ["Power Iteration", "np.linalg.eig\n(validation)"],
        [estimated_value, reference_value],
        color=["tab:blue", "tab:orange"],
    )
    axes[0].bar_label(bars, fmt="%.6f", padding=3)
    axes[0].set_ylabel("Dominant eigenvalue")
    axes[0].set_title("Eigenvalue comparison")
    axes[0].grid(axis="y", alpha=0.25)

    origin = np.zeros(2)
    axes[1].quiver(
        *origin,
        estimated_vector[0],
        estimated_vector[1],
        angles="xy",
        scale_units="xy",
        scale=1,
        color="tab:green",
        width=0.025,
    )
    axes[1].set_xlim(-1.1, 1.1)
    axes[1].set_ylim(-1.1, 1.1)
    axes[1].set_aspect("equal", adjustable="box")
    axes[1].axhline(0.0, color="0.75", linewidth=0.8)
    axes[1].axvline(0.0, color="0.75", linewidth=0.8)
    axes[1].grid(alpha=0.25)
    axes[1].set_xlabel("v[0]")
    axes[1].set_ylabel("v[1]")
    axes[1].set_title("Estimated dominant eigenvector")

    figure.suptitle(
        "Power Iteration: iterations={} | value error={:.3%} | residual={:.2e}".format(
            iterations,
            validation["relative_value_error"],
            validation["residual_norm"],
        ),
        fontsize=12,
    )
    figure.tight_layout()
    path = save_figure(figure, "power_iteration.png", output_dir)
    return path, validation


def svd_reconstruct(
    image: Array,
    rank: int,
    clip_range: Tuple[float, float] = (0.0, 1.0),
) -> Tuple[Array, int]:
    """Reconstruct a grayscale image using a truncated rank-k SVD.

    The reconstruction is ``A_k = U_k @ diag(S_k) @ Vt_k``. A requested
    rank above the matrix rank limit is capped at ``min(image.shape)``.
    """

    pixels = np.asarray(image, dtype=float)
    if pixels.ndim != 2 or pixels.size == 0:
        raise ValueError("image must be a non-empty 2D grayscale array")
    if not np.all(np.isfinite(pixels)):
        raise ValueError("image must contain only finite values")
    if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)) or rank <= 0:
        raise ValueError("rank must be a positive integer")
    if len(clip_range) != 2 or not np.all(np.isfinite(clip_range)):
        raise ValueError("clip_range must contain two finite values")
    clip_min, clip_max = float(clip_range[0]), float(clip_range[1])
    if clip_min >= clip_max:
        raise ValueError("clip_range minimum must be smaller than maximum")

    effective_rank = min(int(rank), min(pixels.shape))
    left_vectors, singular_values, right_vectors_transposed = np.linalg.svd(
        pixels, full_matrices=False
    )
    reconstructed = (
        left_vectors[:, :effective_rank]
        @ np.diag(singular_values[:effective_rank])
        @ right_vectors_transposed[:effective_rank, :]
    )
    return np.clip(reconstructed, clip_min, clip_max), effective_rank


def svd_storage_stats(image_shape: Sequence[int], rank: int) -> Dict[str, float]:
    """Return storage statistics for a rank-k SVD representation.

    A dense ``m x n`` image stores ``m*n`` scalars. Its truncated SVD stores
    ``k*(m+n+1)`` scalars for ``U_k``, singular values, and ``Vt_k``.
    """

    if len(image_shape) != 2:
        raise ValueError("image_shape must contain exactly two dimensions")
    rows, columns = int(image_shape[0]), int(image_shape[1])
    if rows <= 0 or columns <= 0:
        raise ValueError("image dimensions must be positive")
    if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)) or rank <= 0:
        raise ValueError("rank must be a positive integer")

    effective_rank = min(int(rank), rows, columns)
    original_values = rows * columns
    compressed_values = effective_rank * (rows + columns + 1)
    storage_ratio = compressed_values / original_values
    return {
        "requested_rank": float(rank),
        "effective_rank": float(effective_rank),
        "original_values": float(original_values),
        "svd_values": float(compressed_values),
        "storage_ratio": float(storage_ratio),
        "space_saving": float(1.0 - storage_ratio),
    }


def create_sample_grayscale_image(
    size: int = 64,
    output_path: Optional[PathLike] = None,
) -> Tuple[Array, Path]:
    """Create and save a deterministic synthetic grayscale demo image.

    The image combines smooth Gaussian blobs, rings, a checker pattern, and
    seeded noise. It is generated locally and has no external copyright source.
    """

    if size < 8 or size > 64:
        raise ValueError("size must be between 8 and 64 pixels")

    coordinates = np.linspace(-1.0, 1.0, size)
    x_grid, y_grid = np.meshgrid(coordinates, coordinates)
    blob_one = np.exp(-8.0 * ((x_grid + 0.35) ** 2 + (y_grid - 0.25) ** 2))
    blob_two = 0.8 * np.exp(-14.0 * ((x_grid - 0.4) ** 2 + (y_grid + 0.35) ** 2))
    rings = 0.18 * (1.0 + np.cos(18.0 * np.sqrt(x_grid**2 + y_grid**2)))
    checker = 0.18 * (
        (np.floor((x_grid + 1.0) * 6) + np.floor((y_grid + 1.0) * 6)) % 2
    )
    diagonal = 0.35 * np.exp(-80.0 * (y_grid - 0.55 * x_grid) ** 2)
    noise = np.random.default_rng(DEFAULT_SEED).normal(0.0, 0.025, (size, size))
    image = blob_one + blob_two + rings + checker + diagonal + noise
    image -= image.min()
    image /= image.max()

    destination = (
        Path(output_path)
        if output_path is not None
        else PROJECT_ROOT / "assets" / "sample_grayscale.png"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(destination, image, cmap="gray", vmin=0.0, vmax=1.0)
    return image, destination.resolve()


def plot_svd_compression(
    image: Array,
    requested_ranks: Sequence[int] = (10, 50, 100),
    output_dir: Optional[PathLike] = None,
) -> Tuple[Path, Dict[int, Dict[str, float]]]:
    """Plot an original grayscale image beside multiple SVD reconstructions."""

    pixels = np.asarray(image, dtype=float)
    if len(requested_ranks) == 0:
        raise ValueError("requested_ranks must not be empty")

    figure, axes = plt.subplots(1, len(requested_ranks) + 1, figsize=(4 * (len(requested_ranks) + 1), 4))
    axes_array = np.atleast_1d(axes)
    axes_array[0].imshow(pixels, cmap="gray", vmin=0.0, vmax=1.0)
    axes_array[0].set_title("Original\n{}x{}".format(*pixels.shape))
    axes_array[0].axis("off")

    all_stats: Dict[int, Dict[str, float]] = {}
    for axis, requested_rank in zip(axes_array[1:], requested_ranks):
        reconstructed, effective_rank = svd_reconstruct(pixels, requested_rank)
        stats = svd_storage_stats(pixels.shape, requested_rank)
        mean_squared_error = float(np.mean((pixels - reconstructed) ** 2))
        stats["mean_squared_error"] = mean_squared_error
        all_stats[int(requested_rank)] = stats

        full_rank_note = " (full rank)" if effective_rank == min(pixels.shape) else ""
        axis.imshow(reconstructed, cmap="gray", vmin=0.0, vmax=1.0)
        axis.set_title(
            "requested k={}\neffective k={}{}\nMSE={:.2e}".format(
                requested_rank,
                effective_rank,
                full_rank_note,
                mean_squared_error,
            )
        )
        axis.axis("off")

    figure.suptitle("SVD Grayscale Image Reconstruction", fontsize=14)
    figure.tight_layout()
    path = save_figure(figure, "svd_compression.png", output_dir)
    return path, all_stats


def run_linear_algebra_demo(
    output_dir: Optional[PathLike] = None,
    asset_dir: Optional[PathLike] = None,
) -> Dict[str, object]:
    """Run all required linear algebra experiments and save their figures."""

    destination = ensure_output_dir(output_dir)
    asset_destination = (
        Path(asset_dir) if asset_dir is not None else PROJECT_ROOT / "assets"
    )
    asset_destination.mkdir(parents=True, exist_ok=True)

    transformations_path, transformation_metrics = plot_linear_transformations(destination)
    matrix = np.array([[4.0, 1.0], [1.0, 3.0]])
    eigenvalue, eigenvector, iterations = power_iteration(matrix)
    power_path, power_validation = plot_power_iteration_result(
        matrix, eigenvalue, eigenvector, iterations, destination
    )
    if power_validation["relative_value_error"] > 0.05:
        raise AssertionError("Power Iteration eigenvalue error exceeds 5%")

    image, asset_path = create_sample_grayscale_image(
        64, asset_destination / "sample_grayscale.png"
    )
    svd_path, svd_stats = plot_svd_compression(image, (10, 50, 100), destination)

    return {
        "transformation_path": transformations_path,
        "transformation_metrics": transformation_metrics,
        "power_iteration_path": power_path,
        "dominant_eigenvalue": eigenvalue,
        "dominant_eigenvector": eigenvector,
        "power_iterations": iterations,
        "power_validation": power_validation,
        "asset_path": asset_path,
        "svd_path": svd_path,
        "svd_stats": svd_stats,
    }


def _print_demo_summary(results: Dict[str, object]) -> None:
    """Print key numerical checks from ``run_linear_algebra_demo``."""

    print("Linear transformation area checks:")
    transformation_metrics = results["transformation_metrics"]
    if isinstance(transformation_metrics, dict):
        for name, metrics in transformation_metrics.items():
            print(
                "  {}: |det|={:.6f}, ratio={:.6f}, error={:.3%}".format(
                    name,
                    metrics["determinant_scale"],
                    metrics["observed_area_ratio"],
                    metrics["relative_error"],
                )
            )
    validation = results["power_validation"]
    if isinstance(validation, dict):
        print(
            "Power Iteration: lambda={:.8f}, iterations={}, relative error={:.3%}".format(
                results["dominant_eigenvalue"],
                results["power_iterations"],
                validation["relative_value_error"],
            )
        )
    print("Saved:")
    for key in ("transformation_path", "power_iteration_path", "asset_path", "svd_path"):
        print("  {}".format(results[key]))


if __name__ == "__main__":
    _print_demo_summary(run_linear_algebra_demo())


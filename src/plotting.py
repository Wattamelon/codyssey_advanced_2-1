"""Shared helpers for saving mission visualizations in headless environments."""

from pathlib import Path
from typing import Optional, Union

import matplotlib

# Select a non-interactive backend before importing pyplot or creating figures.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure


PathLike = Union[str, Path]
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"


def ensure_output_dir(output_dir: Optional[PathLike] = None) -> Path:
    """Create and return the directory used for generated visualizations.

    Args:
        output_dir: Destination directory. When omitted, the repository's
            ``outputs`` directory is used.

    Returns:
        The resolved output directory path.
    """

    destination = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    destination.mkdir(parents=True, exist_ok=True)
    return destination.resolve()


def save_figure(
    figure: Figure,
    filename: str,
    output_dir: Optional[PathLike] = None,
    dpi: int = 150,
    close: bool = True,
) -> Path:
    """Save a Matplotlib figure as a PNG and return the resulting path.

    Args:
        figure: Matplotlib figure to save.
        filename: Output filename. A ``.png`` suffix is added when omitted.
        output_dir: Destination directory. Defaults to ``outputs`` at the
            repository root.
        dpi: Raster resolution in dots per inch. Must be positive.
        close: Close the figure after saving to release resources.

    Returns:
        Absolute path to the saved PNG file.

    Raises:
        ValueError: If ``filename`` is empty, has a non-PNG suffix, or ``dpi``
            is not positive.
    """

    if not filename or not filename.strip():
        raise ValueError("filename must not be empty")
    if dpi <= 0:
        raise ValueError("dpi must be positive")

    output_name = Path(filename)
    if output_name.name != filename:
        raise ValueError("filename must not contain directory components")
    if output_name.suffix == "":
        output_name = output_name.with_suffix(".png")
    elif output_name.suffix.lower() != ".png":
        raise ValueError("visualizations must be saved as PNG files")

    destination = ensure_output_dir(output_dir) / output_name
    figure.savefig(destination, dpi=dpi, bbox_inches="tight")
    if close:
        plt.close(figure)
    return destination


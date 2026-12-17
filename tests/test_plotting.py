"""Tests for shared plotting helpers."""

import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt

from src.plotting import ensure_output_dir, save_figure


class PlottingHelpersTest(unittest.TestCase):
    """Verify output directory and PNG-saving behavior."""

    def test_ensure_output_dir_creates_nested_directory(self) -> None:
        """The requested output directory is created and resolved."""

        with tempfile.TemporaryDirectory() as temporary_dir:
            destination = Path(temporary_dir) / "nested" / "outputs"
            result = ensure_output_dir(destination)

            self.assertEqual(result, destination.resolve())
            self.assertTrue(result.is_dir())

    def test_save_figure_adds_png_suffix(self) -> None:
        """A suffix-free filename is saved as a non-empty PNG."""

        with tempfile.TemporaryDirectory() as temporary_dir:
            figure, axis = plt.subplots()
            axis.plot([0, 1], [0, 1])

            result = save_figure(figure, "example", temporary_dir)

            self.assertEqual(result.suffix, ".png")
            self.assertTrue(result.is_file())
            self.assertGreater(result.stat().st_size, 0)
            self.assertFalse(plt.fignum_exists(figure.number))

    def test_save_figure_rejects_non_png_suffix(self) -> None:
        """Mission visualizations cannot silently use another format."""

        figure = plt.figure()
        self.addCleanup(plt.close, figure)

        with self.assertRaises(ValueError):
            save_figure(figure, "example.jpg")

    def test_save_figure_rejects_non_positive_dpi(self) -> None:
        """Invalid raster resolutions fail with a clear error."""

        figure = plt.figure()
        self.addCleanup(plt.close, figure)

        with self.assertRaises(ValueError):
            save_figure(figure, "example.png", dpi=0)


if __name__ == "__main__":
    unittest.main()


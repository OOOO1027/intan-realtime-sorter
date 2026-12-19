"""S5. Machado et al. (2009), red and green deficiencies, severity 1.0."""

from itertools import combinations

import numpy as np
import pytest

from intan_realtime_sorter.ui import theme
from intan_realtime_sorter.ui.heatmap_panel import LEGEND_STEPS

_MATRICES = {
    "normal": np.eye(3),
    "protan": np.array(
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ]
    ),
    "deutan": np.array(
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ]
    ),
}


def _simulate(rgb: np.ndarray, mode: str) -> np.ndarray:
    c = rgb / 255
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return (lin @ _MATRICES[mode].T).clip(0, 1)


def _lab(lin: np.ndarray) -> np.ndarray:
    lms = (
        lin
        @ np.array(
            [
                [0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005],
            ]
        ).T
    )
    return (
        np.cbrt(lms)
        @ np.array(
            [
                [0.2104542553, 0.793617785, -0.0040720468],
                [1.9779984951, -2.428592205, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.808675766],
            ]
        ).T
        * 100
    )


@pytest.mark.parametrize("mode", list(_MATRICES))
def test_heatmap(mode: str) -> None:
    """Check all 256 ink choices and the eight labeled legend swatches."""
    ramp = theme.build_heatmap_lut()[:, :3]
    lin = _simulate(ramp, mode)
    y = lin @ [0.2126, 0.7152, 0.0722]
    ink = [theme.cell_ink(rgb) == "#000000" for rgb in ramp]
    contrast = np.where(ink, (y + 0.05) / 0.05, 1.05 / (y + 0.05))
    spacing = np.linalg.norm(np.diff(_lab(lin[list(LEGEND_STEPS)]), axis=0), axis=1)
    print(mode, "contrast", contrast.min(), "steps", spacing.min())
    assert np.all(np.diff(y) <= 0) and contrast.min() >= 4.5 and spacing.min() >= 8


@pytest.mark.parametrize("mode", list(_MATRICES))
@pytest.mark.parametrize("palette", ["units", "states"])
def test_colors(mode: str, palette: str) -> None:
    """All unit and state pairs must be separated even without their distinct glyphs."""
    colors = (
        theme.UNIT_COLORS
        if palette == "units"
        else (theme.ACCENT_PRIMARY, theme.ACCENT_SUCCESS, theme.ACCENT_WARNING, theme.ACCENT_DANGER)
    )
    rgb = np.asarray([list(bytes.fromhex(c[1:])) for c in colors])
    y = _lab(_simulate(rgb, mode))
    delta = min(np.linalg.norm(a - b) for a, b in combinations(y, 2))
    print(mode, palette, "min distance", delta)
    assert delta >= 8

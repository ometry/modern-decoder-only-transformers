"""Shared visual style for manuscript figures.

Connector convention: keep two-point endpoint clearance beside components
and labels. Use zero start clearance only at a line-to-line junction, never
as a global default. Shallow arrowheads and very short links also need enough
geometric space for the whole head, not just its tip.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


# Keep plotting and font caches out of the project and in a writable location.
_CACHE_ROOT = Path(tempfile.gettempdir()) / "transformer-paper-cache"
(_CACHE_ROOT / "matplotlib").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))

import matplotlib as mpl


_MAGMA = mpl.colormaps["magma"]
COLORS = {
    "tokens": mpl.colors.to_hex(_MAGMA(0.64)),
    "representation": mpl.colors.to_hex(_MAGMA(0.72)),
    "decoder": mpl.colors.to_hex(_MAGMA(0.78)),
    "logits": mpl.colors.to_hex(_MAGMA(0.84)),
    "probabilities": mpl.colors.to_hex(_MAGMA(0.92)),
    "ink": "#000000",
    "muted": "#000000",
}
PALE_COLORS = {
    "module": "#FFFFFF",
    "normalization": "#FFFFFF",
    "paper": "#FFFFFF",
}
HEAD_COLORS = [mpl.colors.to_hex(_MAGMA(value)) for value in (0.64, 0.73, 0.82, 0.91)]


def configure() -> None:
    """Apply the deterministic, print-friendly manuscript style."""
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.edgecolor": COLORS["muted"],
            "axes.labelcolor": COLORS["ink"],
            "xtick.color": COLORS["muted"],
            "ytick.color": COLORS["muted"],
            "grid.color": "#D9D9D9",
            "grid.linewidth": 0.65,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def save_figure(fig: mpl.figure.Figure, script_file: str) -> Path:
    """Save a figure as a vector PDF beside the script that produced it."""
    equalize_local_arrows(fig)
    output = Path(script_file).with_suffix(".pdf")
    fig.savefig(output, facecolor="white")
    return output


def save_native_plot(fig: mpl.figure.Figure, script_file: str,
                     width_pt: float = 390.0, margin_pt: float = 8.0) -> Path:
    """Export numerical plots without scaling text or uneven vertical padding."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.transforms import Bbox

    FigureCanvasAgg(fig)
    fig.canvas.draw()
    bounds = fig.get_tightbbox(fig.canvas.get_renderer())
    width = width_pt / 72
    if bounds.x0 < -0.001 or bounds.x1 > width + 0.001:
        raise ValueError("Plot labels extend beyond the native-width canvas")
    margin = margin_pt / 72
    crop = Bbox.from_bounds(0, bounds.y0 - margin, width,
                            bounds.height + 2 * margin)
    output = Path(script_file).with_suffix(".pdf")
    fig.savefig(output, bbox_inches=crop, pad_inches=0, facecolor="white")
    fig.savefig(output.with_suffix(".png"), bbox_inches=crop,
                pad_inches=0, dpi=160, facecolor="white")
    return output


def equalize_local_arrows(fig: mpl.figure.Figure, length_pt: float = 10.0) -> None:
    """Reflow diagram rows so nearby vertical arrows have equal visible length.

    Insert/remove space at each connector's midpoint, translating complete
    boxes and labels rather than stretching them. Resize the canvas to retain
    the original physical scale, typography, and endpoint clearances. Long
    cache paths, horizontal return links, and diagonal branches keep their
    routing; their endpoints move with the rows they connect.
    """
    from matplotlib.patches import Circle, FancyBboxPatch
    from matplotlib.text import Annotation

    if getattr(fig, "_local_arrows_equalized", False):
        return
    fig.canvas.draw()
    for ax in fig.axes:
        if ax.axison:
            continue  # Numerical plots are not flowcharts.
        low, high = ax.get_ylim()
        units_per_pixel = (high - low) / ax.bbox.height
        points_per_pixel = 72.0 / fig.dpi
        cuts = {}
        for artist in ax.texts:
            if not isinstance(artist, Annotation) or artist.arrow_patch is None:
                continue
            x0, y0 = artist.xyann
            x1, y1 = artist.xy
            raw_pt = (y0 - y1) / units_per_pixel * points_per_pixel
            if abs(x0 - x1) > 1e-8 or not 0 < raw_pt < 40:
                continue
            arrow = artist.arrow_patch
            path = arrow.get_path().transformed(arrow.get_transform())
            # A cramped head can extend backward past its own tail. Measure
            # tail-to-tip, not its bounding height, before creating more room.
            visible_pt = (path.vertices[0, 1] - path.get_extents().ymin) * points_per_pixel
            delta = (length_pt - visible_pt) / points_per_pixel * units_per_pixel
            midpoint = round((y0 + y1) / 2, 8)
            if midpoint in cuts and abs(cuts[midpoint] - delta) > 1e-6:
                raise ValueError("Parallel connectors need matching endpoint settings")
            cuts[midpoint] = delta
        if not cuts:
            continue

        def shifted(y):
            return y + sum(delta for midpoint, delta in cuts.items() if y > midpoint)

        for artist in ax.texts:
            x, y = artist.get_position()
            artist.set_position((x, shifted(y)))
            if isinstance(artist, Annotation):
                x, y = artist.xy
                artist.xy = (x, shifted(y))
        for patch in ax.patches:
            if isinstance(patch, FancyBboxPatch):
                center = patch.get_y() + patch.get_height() / 2
                patch.set_y(shifted(center) - patch.get_height() / 2)
            elif isinstance(patch, Circle):
                x, y = patch.center
                patch.center = (x, shifted(y))
        for line in ax.lines:
            line.set_ydata([shifted(y) for y in line.get_ydata()])

        new_low, new_high = shifted(low), shifted(high)
        width, height = fig.get_size_inches()
        fig.set_size_inches(width, height * (new_high - new_low) / (high - low))
        ax.set_ylim(new_low, new_high)
    fig._local_arrows_equalized = True
    fig.canvas.draw()

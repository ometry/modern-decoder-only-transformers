"""Show how a causal mask removes future-token attention."""

from figure_style import COLORS, configure, save_native_plot
from figure_ordered_vectors import ANGLE_COLOR

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def annotate(ax, values: np.ndarray, formatter, vmin: float, vmax: float) -> None:
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            ax.text(
                column,
                row,
                formatter(values[row, column]),
                ha="center",
                va="center",
                fontsize=8.5,
                color=COLORS["ink"],
            )


def main() -> None:
    configure()
    rng = np.random.default_rng(4)
    scores = rng.normal(size=(4, 4))
    allowed = np.tril(np.ones((4, 4), dtype=bool))
    mask = np.where(allowed, 0.0, -np.inf)
    masked = scores + mask
    stabilized = masked - np.max(masked, axis=1, keepdims=True)
    weights = np.exp(stabilized)
    weights /= weights.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 3, figsize=(390 / 72, 174 / 72))
    panels = [
        (scores, r"Scores $S$", lambda value: f"{value:.1f}"),
        (allowed.astype(float), r"Causal mask $M$", lambda value: "0" if value else r"$-\infty$"),
        (weights, r"Weights $A$", lambda value: f"{value:.2f}"),
    ]
    labels = ["1", "2", "3", "4"]
    # Use the same magma-purple hue as Figure 5, blended with white so the
    # black numerical labels remain readable even in the darkest cells.
    light_purple = LinearSegmentedColormap.from_list(
        "light_rope_purple", [np.ones(3), 0.5 + 0.5 * np.asarray(ANGLE_COLOR[:3])]
    )
    # All panels share this colormap; their numerical ranges differ because
    # scores, mask indicators, and probabilities represent different quantities.
    for panel_label, ax, (values, title, formatter) in zip("abc", axes, panels):
        vmin = float(values.min()) if title.startswith("Scores") else 0.0
        vmax = float(values.max()) if title.startswith("Scores") else 1.0
        ax.imshow(values, cmap=light_purple, vmin=vmin, vmax=vmax)
        annotate(ax, values, formatter, vmin, vmax)
        ax.set_title(f"({panel_label}) {title}", weight="bold")
        ax.set_xlabel(r"Key position $j$")
        ax.set_ylabel(r"Query position $i$")
        ax.set_xticks(range(4), labels)
        ax.set_yticks(range(4), labels)
    fig.tight_layout()

    save_native_plot(fig, __file__)
    plt.close(fig)


if __name__ == "__main__":
    main()

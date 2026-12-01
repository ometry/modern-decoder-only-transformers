"""Compare actual RoPE angles across token positions and feature pairs."""

from math import cos, degrees, sin

from figure_style import configure, save_native_plot

from matplotlib import colormaps, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, Wedge


HEAD_WIDTH = 24
ROTARY_BASE = 10000
ANGLE_COLOR = colormaps["magma"](0.35)


def angle_panel(ax, position: int, pair: int) -> None:
    """Show the RoPE angle itself, measured counterclockwise from +x."""
    omega = ROTARY_BASE ** (-2 * pair / HEAD_WIDTH)
    angle = position * omega
    ax.set_aspect("equal")
    ax.set_xlim(-1.20, 1.20)
    ax.set_ylim(-1.30, 1.18)
    ax.axis("off")
    ax.add_patch(Circle((0, 0), 1, fill=False, edgecolor="#D9D9D9", lw=0.6))
    ax.plot([-1.08, 1.08], [0, 0], color="#B3B3B3", lw=0.55)
    ax.plot([0, 0], [-1.08, 1.08], color="#B3B3B3", lw=0.55)
    # These unarrowed radii only delimit an angle; they are not query/key
    # vectors. A sector avoids oversized arrowheads at very small angles.
    ax.plot([0, 1], [0, 0], color="#777777", lw=0.7)
    ax.plot([0, cos(angle)], [0, sin(angle)], color="#777777", lw=0.7)
    if angle > 0:
        ax.add_patch(Wedge((0, 0), 0.82, theta1=0, theta2=degrees(angle),
                           facecolor=ANGLE_COLOR, edgecolor="none", alpha=0.16))
        ax.add_patch(Arc((0, 0), 1.64, 1.64, theta1=0, theta2=degrees(angle),
                         color=ANGLE_COLOR, lw=1.2, zorder=3))
    ax.text(0, -1.20, rf"$p_t\omega_r={degrees(angle):.1f}^\circ$", ha="center", va="center")


def main() -> None:
    configure()
    fig = plt.figure(figsize=(390 / 72, 380 / 72))
    # Draw one shared grid in figure coordinates; the square data axes remain
    # inset inside its cells, so equal-aspect plots cannot shift the borders.
    left, data_left, right = 0.025, 0.145, 0.98
    bottom, data_top, top = 0.095, 0.885, 0.97
    cell_width = (right - data_left) / 4
    cell_height = (data_top - bottom) / 4
    border_x = [left] + [data_left + i * cell_width for i in range(5)]
    border_y = [bottom + i * cell_height for i in range(5)] + [top]
    for x in border_x:
        fig.add_artist(Line2D([x, x], [bottom, top], transform=fig.transFigure,
                              color="#B3B3B3", linewidth=0.55))
    for y in border_y:
        fig.add_artist(Line2D([left, right], [y, y], transform=fig.transFigure,
                              color="#B3B3B3", linewidth=0.55))

    for row, position in enumerate(range(4)):
        cell_bottom = data_top - (row + 1) * cell_height
        for column, pair in enumerate(range(4)):
            cell_left = data_left + column * cell_width
            ax = fig.add_axes([cell_left + 0.012, cell_bottom + 0.010,
                               cell_width - 0.024, cell_height - 0.020])
            angle_panel(ax, position, pair)
            if row == 0:
                omega = ROTARY_BASE ** (-2 * pair / HEAD_WIDTH)
                fig.text(
                    cell_left + cell_width / 2, (data_top + top) / 2,
                    rf"Pair $r={pair}$" + "\n" + rf"$\omega_r={omega:.4g}$",
                    ha="center", va="center",
                )
        fig.text((left + data_left) / 2, cell_bottom + cell_height / 2,
                 "Position\n" + rf"$p_t={position}$", ha="center", va="center")
    save_native_plot(fig, __file__)
    plt.close(fig)


if __name__ == "__main__":
    main()

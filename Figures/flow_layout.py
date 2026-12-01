"""Print-size geometry shared by every manuscript flowchart.

Coordinates are PDF points, with y increasing downwards. Text bounds rather
than baselines determine row spacing. The manuscript applies one shared scale.
"""

from dataclasses import dataclass, field
from pathlib import Path

from figure_style import COLORS, configure

from matplotlib import pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

FONT = 8.5
BOX_HEIGHT = 32.0
HEAD_HEIGHT = 44.0
LINE_GAP = 2.5
CLEARANCE = 3.0
ARROW_LENGTH = 10.0
# The -|> head is 0.4 times the 8-point mutation scale. Branch stems
# match the exposed shaft, not the full distance through the filled head.
ARROW_SHAFT_LENGTH = ARROW_LENGTH - 0.4 * 8.0
GAP = 2 * CLEARANCE + ARROW_LENGTH
MARGIN = 8.0
WIDTH = 390.0


@dataclass
class Node:
    x: float
    top: float
    bottom: float
    left: float
    right: float
    artists: list = field(default_factory=list)

    @property
    def y(self):
        return (self.top + self.bottom) / 2

    @property
    def height(self):
        return self.bottom - self.top


class FlowChart:
    def __init__(self, width=WIDTH, *, fit_width=False, fit_center_x=None):
        configure()
        self.width = width
        self.fit_width = fit_width
        self.fit_center_x = fit_center_x
        self.fig = plt.figure(figsize=(width / 72, 800 / 72))
        FigureCanvasAgg(self.fig)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(800, 0)
        self.ax.axis("off")
        self.nodes = []
        self.local_arrows = []
        self.boxes = []

    def variable(self, x, top, lines, *, bold_first=True, ha="center",
                 family=None, fontsize=FONT, background=False):
        if isinstance(lines, str):
            lines = (lines,)
        artists, left, right = [], float("inf"), -float("inf")
        cursor = top
        for i, line in enumerate(lines):
            artist = self.ax.text(
                x, cursor, line, ha=ha, va="top", fontsize=fontsize,
                weight="bold" if i == 0 and bold_first else "normal",
                family=family,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5}
                if background else None,
            )
            self.fig.canvas.draw()
            bounds = artist.get_window_extent(self.fig.canvas.get_renderer())
            inverse = self.ax.transData.inverted()
            actual_top = inverse.transform((0, bounds.y1))[1]
            actual_bottom = inverse.transform((0, bounds.y0))[1]
            artist.set_y(cursor + cursor - actual_top)
            height = actual_bottom - actual_top
            left = min(left, inverse.transform((bounds.x0, 0))[0])
            right = max(right, inverse.transform((bounds.x1, 0))[0])
            artists.append(artist)
            cursor += height + LINE_GAP
        node = Node(x, top, cursor - LINE_GAP, left, right, artists)
        self.nodes.append(node)
        return node

    def component(self, x, top, width, title, detail="", *, head=False):
        details = (detail,) if isinstance(detail, str) and detail else tuple(detail) if detail else ()
        text = self.variable(x, top, (title, *details))
        height = HEAD_HEIGHT if head else BOX_HEIGHT
        if text.height > height - 6:
            raise ValueError(f"Component text is too tall: {title!r} ({text.height:.1f} pt)")
        if text.right - text.left > width - 8:
            raise ValueError(f"Component text is too wide: {title!r} ({text.right - text.left:.1f} pt for {width:.1f} pt)")
        offset = (height - text.height) / 2
        for artist in text.artists:
            artist.set_y(artist.get_position()[1] + offset)
        self.nodes.remove(text)
        patch = FancyBboxPatch(
            (x - width / 2, top), width, height,
            boxstyle="round,pad=0,rounding_size=2", facecolor="white",
            edgecolor=COLORS["ink"], linewidth=0.8,
        )
        self.ax.add_patch(patch)
        node = Node(x, top, top + height, x - width / 2, x + width / 2,
                    [patch, *text.artists])
        self.nodes.append(node)
        self.boxes.append((node, head))
        return node

    def after(self, node):
        return node.bottom + GAP

    def line(self, points, *, color="black", linewidth=0.8):
        return self.ax.plot(*zip(*points), color=color, lw=linewidth)[0]

    def dot(self, x, y):
        patch = Circle((x, y), 1.2, facecolor="black", edgecolor="none", zorder=4)
        self.ax.add_patch(patch)
        return patch

    def arrow(self, start, end, *, local=False):
        arrow = FancyArrowPatch(start, end, arrowstyle="-|>",
                                mutation_scale=8, linewidth=0.8,
                                shrinkA=0, shrinkB=0, color="black")
        self.ax.add_patch(arrow)
        # FancyArrowPatch retracts its filled tip slightly for the stroke.
        # Compensate so the visible tip, not its nominal target, ends here.
        self.fig.canvas.draw()
        dx, dy = end[0] - start[0], end[1] - start[1]
        length = (dx * dx + dy * dy) ** 0.5
        if dx == 0 and dy > 0:
            correction = end[1] - arrow.get_path().get_extents().ymax
        elif dy == 0 and dx < 0:
            correction = arrow.get_path().get_extents().xmin - end[0]
        elif dy == 0 and dx > 0:
            correction = end[0] - arrow.get_path().get_extents().xmax
        else:
            correction = 0
        arrow.set_positions(start, (end[0] + correction * dx / length,
                                    end[1] + correction * dy / length))
        if local:
            self.local_arrows.append((arrow, start, end))
        return arrow

    def connect(self, source, target, *, x=None, local=True):
        x = source.x if x is None else x
        start = (x, source.bottom + CLEARANCE)
        end = (x, target.top - CLEARANCE)
        if local and abs(end[1] - start[1] - ARROW_LENGTH) > 0.01:
            raise ValueError(f"Local connector gap is not {GAP} pt")
        return self.arrow(start, end, local=local)

    def add(self, x, top):
        radius = 6
        self.ax.add_patch(Circle((x, top + radius), radius,
                                facecolor="white", edgecolor="black", linewidth=0.8))
        self.ax.text(x, top + radius, "+", ha="center", va="center",
                     weight="bold", fontsize=FONT)
        node = Node(x, top, top + 2 * radius, x - radius, x + radius)
        self.nodes.append(node)
        return node

    def save(self, script_file):
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        inverse = self.ax.transData.inverted()
        bounds = []
        for artist in [*self.ax.texts, *self.ax.patches, *self.ax.lines]:
            if not artist.get_visible():
                continue
            extent = artist.get_window_extent(renderer)
            if extent.width == 0 and extent.height == 0:
                continue
            bounds.append((inverse.transform((extent.x0, extent.y1)),
                           inverse.transform((extent.x1, extent.y0))))
        top = min(pair[0][1] for pair in bounds)
        bottom = max(pair[1][1] for pair in bounds)
        if self.fit_width:
            # Crop spare canvas space without rescaling text or connectors.
            left = min(pair[0][0] for pair in bounds) - MARGIN
            right = max(pair[1][0] for pair in bounds) + MARGIN
            if self.fit_center_x is not None:
                # Keep the main flow column centered, leaving extra blank
                # canvas opposite an asymmetric return or residual route.
                half_width = max(self.fit_center_x - left,
                                 right - self.fit_center_x)
                left = self.fit_center_x - half_width
                right = self.fit_center_x + half_width
            self.width = right - left
            self.ax.set_xlim(left, right)
        height = bottom - top + 2 * MARGIN
        self.fig.set_size_inches(self.width / 72, height / 72)
        self.ax.set_ylim(bottom + MARGIN, top - MARGIN)
        self.fig.canvas.draw()
        for arrow, start, end in self.local_arrows:
            actual = arrow.get_path().get_extents().ymax - start[1]
            if abs(actual - ARROW_LENGTH) > 0.05:
                raise ValueError(f"Visible local arrow is {actual:.3f}, not {ARROW_LENGTH} pt")
        output = Path(script_file).with_suffix(".pdf")
        self.fig.savefig(output, bbox_inches=None, pad_inches=0, facecolor="white")
        self.fig.savefig(output.with_suffix(".png"), bbox_inches=None,
                         pad_inches=0, dpi=160, facecolor="white")
        plt.close(self.fig)
        return output

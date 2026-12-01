"""Training and inference drawn at the common manuscript print size."""

from flow_layout import CLEARANCE, FlowChart, MARGIN
from matplotlib.patches import Rectangle
from matplotlib.path import Path


def dashed_control(chart, arrow):
    """Dash only the shaft, leaving the filled control-arrow head solid."""
    arrow.set_linestyle("solid")
    arrow.set_edgecolor("none")
    path = arrow.get_path()
    subpaths = [index for index, code in enumerate(path.codes) if code == Path.MOVETO]
    if len(subpaths) != 2:
        raise ValueError("Expected separate shaft and filled-head arrow paths")
    head = [point for point, code in zip(
        path.vertices[subpaths[1]:], path.codes[subpaths[1]:],
    ) if code != Path.CLOSEPOLY]
    shaft_end = (head[0] + head[-1]) / 2
    shaft = chart.line([path.vertices[0], shaft_end])
    shaft.set_linestyle((0, (2, 1.6)))
    return shaft


def main() -> None:
    panel_width, panel_gap, panel_padding = 197, 10, 12
    chart = FlowChart(width=2 * MARGIN + 2 * panel_width + panel_gap)
    panel_lefts = (MARGIN, MARGIN + panel_width + panel_gap)
    panel_rights = tuple(x + panel_width for x in panel_lefts)
    panel_centers = tuple(x + panel_width / 2 for x in panel_lefts)
    left, right = tuple(x + 81 for x in panel_lefts)
    training_title = chart.variable(panel_centers[0], MARGIN + panel_padding, "(a) Training")
    inference_title = chart.variable(panel_centers[1], MARGIN + panel_padding, "(b) Inference")
    top = max(training_title.bottom, inference_title.bottom) + 12
    training = [chart.variable(left, top, (
        r"$B$ sequences of $T$ positions",
        r"Ground-truth $x,y\in\mathbb{Z}^{B\times T}$"))]
    inference = [chart.variable(right, top, (
        "Current prefix IDs", r"$x\in\mathbb{Z}^{1\times n}$ (length grows)"))]

    train_steps = [
        ("component", "Decoder-only model", ""),
        ("variable", "Logits", r"$Z\in\mathbb{R}^{B\times T\times N_v}$"),
        ("component", "Cross-entropy", "Compare with target IDs"),
        ("variable", r"Loss over $BT$ targets", r"Scalar $\mathcal{L}\in\mathbb{R}$"),
        ("component", "AdamW update", "Backpropagate the loss"),
        ("variable", "Updated learned parameters", "Ready for the next batch"),
    ]
    inference_steps = [
        ("component", "Decoder-only model", ""),
        ("variable", "Last-row logits", r"$z_n\in\mathbb{R}^{1\times N_v}$"),
        ("component", "Select and append", "Choose one subword ID"),
        ("variable", "Longer prefix IDs", r"$x\leftarrow[x,x_{n+1}]$"),
    ]
    for x, nodes, steps in [(left, training, train_steps), (right, inference, inference_steps)]:
        for kind, title, detail in steps:
            top = chart.after(nodes[-1])
            node = chart.component(x, top, 144, title, detail) if kind == "component" else chart.variable(x, top, (title, detail))
            chart.connect(nodes[-1], node)
            nodes.append(node)

    # Logits flow directly into cross-entropy. The dashed branch names the
    # conceptual choice to supply observed tokens, not a logit transform or
    # a sequence of separate model passes: all T positions run in parallel.
    train_decoder, logits, cross_entropy = training[1:4]
    branch_y = (logits.bottom + cross_entropy.top) / 2
    inner_x = panel_rights[0] - 22
    inner_return = chart.line([
        (left, branch_y), (inner_x, branch_y), (inner_x, train_decoder.y),
    ])
    inner_return.set_linestyle((0, (2, 1.6)))
    inner_tip = chart.arrow(
        (inner_x, train_decoder.y),
        (train_decoder.right + CLEARANCE, train_decoder.y),
    )
    inner_shaft = dashed_control(chart, inner_tip)
    training_routes = [inner_return, inner_tip, inner_shaft]
    inner_label = chart.variable(
        inner_x - 8, train_decoder.bottom + CLEARANCE + 2,
        ("Teacher", "forcing", r"$y_{b,t}$"),
        bold_first=False, background=True,
    )

    # A separate solid loop begins only after the parameter update and
    # returns to the next batch, outside the conceptual token-level loop.
    outer_x = panel_rights[0] - MARGIN
    training_routes.append(chart.line([
        (training[-1].right + CLEARANCE, training[-1].y),
        (outer_x, training[-1].y), (outer_x, training[0].y),
    ]))
    training_routes.append(chart.arrow(
        (outer_x, training[0].y),
        (training[0].right + CLEARANCE, training[0].y),
    ))
    batch_label = chart.variable(
        outer_x - 4, training[4].y - 10, ("Next", "batch"),
        bold_first=False, ha="right",
    )

    decoder, longer = inference[1], inference[-1]
    return_x = panel_rights[1] - 22
    inference_routes = [chart.line([(longer.right + CLEARANCE, longer.y), (return_x, longer.y), (return_x, decoder.y)])]
    inference_routes.append(chart.arrow((return_x, decoder.y), (decoder.right + CLEARANCE, decoder.y)))
    label = chart.variable(return_x, 0, "Repeat", bold_first=False, background=True)
    offset = (longer.y + decoder.y - label.height) / 2
    for artist in label.artists:
        artist.set_y(artist.get_position()[1] + offset)
    label.top += offset
    label.bottom += offset
    note = chart.variable(panel_centers[1], 0, "One piece is appended per pass.", bold_first=False)
    offset = training[-1].bottom - note.bottom
    for artist in note.artists:
        artist.set_y(artist.get_position()[1] + offset)
    note.top += offset
    note.bottom += offset

    # Matching gray outlines group the two flows without resembling the
    # rounded black component boxes. Their shared bottom follows the longer
    # training flow, with equal padding above the titles and below the text.
    panel_bottom = training[-1].bottom + panel_padding
    for x in panel_lefts:
        chart.ax.add_patch(Rectangle(
            (x, MARGIN), panel_width, panel_bottom - MARGIN,
            fill=False, edgecolor="#A6A6A6", linewidth=0.6, zorder=0,
        ))
    for x, nodes in zip(panel_lefts, (
        [training_title, *training, inner_label, batch_label],
        [inference_title, *inference, label, note],
    )):
        for node in nodes:
            if not (x + 3 <= node.left and node.right <= x + panel_width - 3
                    and MARGIN + 3 <= node.top and node.bottom <= panel_bottom - 3):
                raise ValueError("Training/inference content extends beyond its panel")
    chart.fig.canvas.draw()
    renderer = chart.fig.canvas.get_renderer()
    inverse = chart.ax.transData.inverted()
    for x, routes in zip(panel_lefts, (training_routes, inference_routes)):
        for route in routes:
            extent = route.get_window_extent(renderer)
            route_left, route_bottom = inverse.transform((extent.x0, extent.y0))
            route_right, route_top = inverse.transform((extent.x1, extent.y1))
            if not (x + 3 <= route_left and route_right <= x + panel_width - 3
                    and MARGIN + 3 <= route_top and route_bottom <= panel_bottom - 3):
                raise ValueError("Training/inference route extends beyond its panel")
    chart.save(__file__)


if __name__ == "__main__":
    main()

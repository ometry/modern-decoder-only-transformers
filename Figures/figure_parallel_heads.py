"""Show parallel attention heads, concatenation, and output projection."""

from flow_layout import ARROW_LENGTH, ARROW_SHAFT_LENGTH, CLEARANCE, FlowChart


def main() -> None:
    chart = FlowChart()
    center, head_x = 195.0, (65.0, 195.0, 325.0)
    source = chart.variable(
        center, 8, r"Normalized input $\widetilde X\in\mathbb{R}^{T\times D}$"
    )
    # The continuous fanout carries the whole normalized input to each head.
    input_bus_y = source.bottom + CLEARANCE + ARROW_SHAFT_LENGTH
    chart.line([(center, source.bottom + CLEARANCE), (center, input_bus_y)])
    chart.line([(head_x[0], input_bus_y), (head_x[-1], input_bus_y)])
    head_top = input_bus_y + ARROW_LENGTH + CLEARANCE
    outputs = []
    for x, index in zip(head_x, ("1", "h", "H")):
        head = chart.component(
            x, head_top, 112, rf"Head ${index}$",
            ("Learned projections", "Causal attention"), head=True,
        )
        chart.arrow((x, input_bus_y),
                    (x, input_bus_y + ARROW_LENGTH), local=True)
        output = chart.variable(
            x, chart.after(head),
            rf"$O^{{({index})}}\in\mathbb{{R}}^{{T\times D_{{\mathrm{{H}}}}}}$",
            bold_first=False,
        )
        chart.connect(head, output)
        outputs.append(output)
    for left_x, right_x in zip(head_x, head_x[1:]):
        gap_center = (left_x + right_x) / 2
        chart.variable(gap_center, head_top + 15, r"$\cdots$", bold_first=False)
        chart.variable(gap_center, outputs[0].top, r"$\cdots$", bold_first=False)

    # Gather the separate outputs at a merge bus, then concatenate features.
    output_bus_y = outputs[0].bottom + CLEARANCE + ARROW_SHAFT_LENGTH
    for output in outputs:
        chart.line([(output.x, output.bottom + CLEARANCE), (output.x, output_bus_y)])
    chart.line([(head_x[0], output_bus_y), (head_x[-1], output_bus_y)])
    concatenate = chart.component(
        center, output_bus_y + ARROW_LENGTH + CLEARANCE, 265, "Concatenate heads",
        r"Join feature axes; $D=HD_{\mathrm{H}}$",
    )
    chart.arrow((center, output_bus_y),
                (center, output_bus_y + ARROW_LENGTH), local=True)
    concatenated = chart.variable(
        center, chart.after(concatenate),
        r"Concatenated output $O_{\mathrm{cat}}\in\mathbb{R}^{T\times D}$",
        bold_first=False,
    )
    chart.connect(concatenate, concatenated)
    projection = chart.component(
        center, chart.after(concatenated), 265, "Output projection",
        r"Learned $W_O\in\mathbb{R}^{D\times D}$",
    )
    chart.connect(concatenated, projection)
    update = chart.variable(
        center, chart.after(projection),
        r"Attention update $U=O_{\mathrm{cat}}W_O\in\mathbb{R}^{T\times D}$",
    )
    chart.connect(projection, update)
    chart.save(__file__)


if __name__ == "__main__":
    main()

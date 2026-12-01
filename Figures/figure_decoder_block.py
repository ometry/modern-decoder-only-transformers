"""Draw a downward-flowing pre-normalized decoder block."""

from flow_layout import CLEARANCE, FlowChart


def residual(chart, center_x, lane_x, source_y, addition) -> None:
    """Route a bypass into the side of a sum without changing its content."""
    chart.line([(center_x, source_y), (lane_x, source_y),
                (lane_x, addition.y)])
    chart.arrow((lane_x, addition.y),
                (addition.right + CLEARANCE, addition.y))


def main() -> None:
    center_x, width = 170.0, 140.0
    chart = FlowChart(fit_width=True, fit_center_x=center_x)
    lane_x = center_x + width / 2 + 16.0
    source = chart.variable(
        center_x, 8, r"Input residual stream $X\in\mathbb{R}^{T\times D}$"
    )
    first_norm = chart.component(
        center_x, chart.after(source), width, "RMSNorm", "Learned scale"
    )
    chart.connect(source, first_norm)
    attention = chart.component(
        center_x, chart.after(first_norm), width,
        "Causal self-attention", "QKV; RoPE; causal mask",
    )
    chart.connect(first_norm, attention)
    first_add = chart.add(center_x, chart.after(attention))
    chart.connect(attention, first_add)

    # The first sum produces Y before the next normalization or residual copy.
    # Join the residual branch partway down the arrow shaft, leaving a
    # visible stem above the fork and the standard gap below the sum circle.
    split_y = first_add.bottom + 2 * CLEARANCE
    second_norm = chart.component(
        center_x, chart.after(first_add), width, "RMSNorm", "Learned scale"
    )
    chart.connect(first_add, second_norm)
    ffn = chart.component(
        center_x, chart.after(second_norm), width, "SwiGLU FFN",
        r"Position-wise $D$ - $D_{\mathrm{FFN}}$ - $D$",
    )
    chart.connect(second_norm, ffn)
    second_add = chart.add(center_x, chart.after(ffn))
    chart.connect(ffn, second_add)
    output = chart.variable(
        center_x, chart.after(second_add),
        r"Output residual stream $X'\in\mathbb{R}^{T\times D}$",
    )
    chart.connect(second_add, output)

    input_split_y = source.bottom + 2 * CLEARANCE
    # Use the same dot-free T-junction at the input and intermediate stream.
    residual(chart, center_x, lane_x, input_split_y, first_add)
    residual(chart, center_x, lane_x, split_y, second_add)
    chart.variable(150, attention.bottom + 5, r"$U$", ha="right")
    chart.variable(150, split_y - 6, r"$Y$", ha="right")
    chart.variable(
        lane_x + 30, (input_split_y + first_add.y) / 2 - 12,
        ("Residual", "path"), bold_first=False,
    )
    chart.variable(
        lane_x + 30, (split_y + second_add.y) / 2 - 12,
        ("Residual", "path"), bold_first=False,
    )
    chart.save(__file__)


if __name__ == "__main__":
    main()

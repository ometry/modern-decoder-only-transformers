"""Draw one attention head with shaped tensors and unobstructed value routing."""

from flow_layout import ARROW_LENGTH, ARROW_SHAFT_LENGTH, CLEARANCE, FlowChart


def main() -> None:
    chart = FlowChart()
    query_x, key_x, value_x = 61.0, 195.0, 329.0
    projection_width = 112.0
    lower_center = (query_x + key_x) / 2
    lower_width = key_x - query_x + projection_width

    source = chart.variable(
        key_x, 8, r"Normalized residual $\widetilde X\in\mathbb{R}^{T\times D}$"
    )
    # A connected trident sends the same residual to all three projections.
    bus_y = source.bottom + CLEARANCE + ARROW_SHAFT_LENGTH
    chart.line([(key_x, source.bottom + CLEARANCE), (key_x, bus_y)])
    chart.line([(query_x, bus_y), (value_x, bus_y)])
    tensors = []
    for x, kind, symbol in [(query_x, "Query", "Q"),
                            (key_x, "Key", "K"),
                            (value_x, "Value", "V")]:
        projection = chart.component(
            x, bus_y + ARROW_LENGTH + CLEARANCE, projection_width, f"{kind} projection",
            rf"Learned $W_{symbol}\in\mathbb{{R}}^{{D\times D_{{\mathrm{{H}}}}}}$",
        )
        chart.arrow((x, bus_y), (x, bus_y + ARROW_LENGTH), local=True)
        tensor = chart.variable(
            x, chart.after(projection),
            rf"${symbol}\in\mathbb{{R}}^{{T\times D_{{\mathrm{{H}}}}}}$",
        )
        chart.connect(projection, tensor)
        tensors.append(tensor)
    query, key, value = tensors

    rotary = chart.component(
        lower_center, chart.after(query), lower_width,
        "Rotary position embedding", "Rotate query and key pairs",
    )
    chart.connect(query, rotary, x=query_x)
    chart.connect(key, rotary, x=key_x)
    rotated = chart.variable(
        lower_center, chart.after(rotary),
        r"$Q_{\mathrm{rot}},K_{\mathrm{rot}}\in\mathbb{R}^{T\times D_{\mathrm{H}}}$",
    )
    chart.connect(rotary, rotated)
    scores = chart.component(
        lower_center, chart.after(rotated), lower_width,
        "Scaled scores + mask + softmax",
        r"$S=Q_{\mathrm{rot}}(K_{\mathrm{rot}})^\top/\sqrt{D_{\mathrm{H}}}$",
    )
    chart.connect(rotated, scores)
    attention = chart.variable(
        lower_center, chart.after(scores),
        r"$A=\mathrm{softmax}(S+M)\in\mathbb{R}^{T\times T}$",
    )
    chart.connect(scores, attention)

    # A and V enter separately, vertically; only Q and K were rotated.
    weighted = chart.component(
        key_x, chart.after(attention), 310,
        "Weighted value sum", r"Multiply $A$ by $V$",
    )
    chart.connect(attention, weighted, x=lower_center)
    chart.connect(value, weighted, x=value_x, local=False)
    chart.variable(
        value_x, (rotary.top + scores.bottom) / 2 - 12,
        (r"Content $V$", "Without rotation"),
        bold_first=False, background=True,
    )
    output = chart.variable(
        key_x, chart.after(weighted),
        r"Head output $O=AV\in\mathbb{R}^{T\times D_{\mathrm{H}}}$",
    )
    chart.connect(weighted, output)
    chart.save(__file__)


if __name__ == "__main__":
    main()

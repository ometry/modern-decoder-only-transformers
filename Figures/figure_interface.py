"""Draw the human view at the manuscript's shared physical figure scale."""

from flow_layout import FlowChart


def main() -> None:
    chart = FlowChart(fit_width=True)
    center = 195.0
    source = chart.variable(center, 0, ("Input string", '"Hello, how are you?"'))
    machine = chart.component(center, chart.after(source), 96, "Machine", "Language model")
    reply = chart.variable(center, chart.after(machine),
                           ("Output string", '"I am doing well, thank you."'))
    chart.connect(source, machine)
    chart.connect(machine, reply)
    chart.save(__file__)


if __name__ == "__main__":
    main()

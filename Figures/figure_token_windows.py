"""Show the actual prompt tokenization as a downward data path."""

from flow_layout import FONT, FlowChart, Node


def main() -> None:
    chart = FlowChart()
    center = 195.0
    prompt = chart.variable(center, 0,
                            'Formatted prompt:  "User: Hello, how are you? | Assistant:"')
    tokenizer = chart.component(center, chart.after(prompt), 170,
                                "Byte-level BPE tokenizer")

    pieces = ["User", ":", "_H", "ell", "o", ",", "_h", "ow", "_a", "re", "_you", "?", r"\n", "Assistant", ":"]
    token_ids = [277, 26, 325, 339, 79, 12, 326, 320, 273, 262, 333, 31, 199, 279, 26]
    # Variable-width cells retain the shared font size and give every piece
    # and its ID the same center without crowding the long "Assistant".
    character_width = FONT * 0.6
    widths = [34.0] + [max(len(piece), len(str(token_id))) * character_width + 6.0
                       for piece, token_id in zip(pieces, token_ids)]
    table_width = sum(widths)
    left, top = center - table_width / 2, chart.after(tokenizer)
    right, bottom = left + table_width, top + 32.0
    chart.line(((left, top), (right, top), (right, bottom), (left, bottom), (left, top)),
               color="#B3B3B3", linewidth=0.7)
    chart.line(((left, top + 16), (right, top + 16)), color="#B3B3B3", linewidth=0.7)
    chart.ax.text(left + 5, top + 8, "Piece", ha="left", va="center", weight="bold", fontsize=FONT)
    chart.ax.text(left + 5, top + 24, "ID", ha="left", va="center", weight="bold", fontsize=FONT)
    cursor = left + widths[0]
    chart.line(((cursor, top), (cursor, bottom)), color="#B3B3B3", linewidth=0.7)
    for cell_width, piece, token_id in zip(widths[1:], pieces, token_ids):
        cell_center = cursor + cell_width / 2
        chart.ax.text(cell_center, top + 8, piece, ha="center", va="center",
                      family="monospace", fontsize=FONT)
        chart.ax.text(cell_center, top + 24, str(token_id), ha="center", va="center",
                      family="monospace", fontsize=FONT)
        cursor += cell_width
        if cursor < right - 0.01:
            chart.line(((cursor, top), (cursor, bottom)), color="#D9D9D9", linewidth=0.55)
    table = Node(center, top, bottom, left, right)
    chart.nodes.append(table)
    ordered = chart.variable(center, chart.after(table),
                             r"Ordered token sequence $x=(x_1,\ldots,x_T)$")
    chart.connect(prompt, tokenizer)
    chart.connect(tokenizer, table)
    chart.connect(table, ordered)
    chart.save(__file__)


if __name__ == "__main__":
    main()

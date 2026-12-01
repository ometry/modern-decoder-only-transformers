"""Open the language-model application as one downward processing path."""

from flow_layout import CLEARANCE, FlowChart


def main() -> None:
    center, width = 195.0, 148.0
    chart = FlowChart(fit_width=True, fit_center_x=center)
    prompt = chart.variable(center, 0, ("Formatted prompt",
                            '"User: Hello, how are you? | Assistant:"'))
    tokenizer = chart.component(center, chart.after(prompt), width, "Byte-level BPE tokenizer")
    ids = chart.variable(center, chart.after(tokenizer),
                         (r"Token IDs $x$", r"$[277,26,325,\ldots,279,26]$"))
    decoder = chart.component(center, chart.after(ids), width, "Decoder-only Transformer",
                              "Process the ordered prefix")
    scores = chart.variable(center, chart.after(decoder),
                            (r"Vocabulary scores $z_T$",
                             r"One score for each of $N_v=400$ subwords"))
    select = chart.component(center, chart.after(scores), width, "Select and append",
                             "Choose one continuation ID")
    sequence = chart.variable(center, chart.after(select),
                              ("Growing token sequence",
                               r"$x\leftarrow[x,303]$  (piece \_I)"))
    detokenizer = chart.component(center, chart.after(sequence), width, "Detokenizer")
    reply = chart.variable(center, chart.after(detokenizer), 'Growing reply:  "I ..."')
    chain = (prompt, tokenizer, ids, decoder, scores, select, sequence, detokenizer, reply)
    for source, target in zip(chain, chain[1:]):
        chart.connect(source, target)

    # Keep the long autoregressive return route outside the local flow lane.
    return_x = 332.0
    chart.line(((sequence.right + CLEARANCE, sequence.y),
                (return_x, sequence.y), (return_x, decoder.y)))
    chart.arrow((return_x, decoder.y), (decoder.right + CLEARANCE, decoder.y))
    label = chart.variable(return_x, 0, ("Repeat with the", "longer sequence"),
                           bold_first=False, background=True)
    shift = (sequence.y + decoder.y) / 2 - label.y
    for artist in label.artists:
        artist.set_y(artist.get_position()[1] + shift)
    label.top += shift
    label.bottom += shift
    chart.save(__file__)


if __name__ == "__main__":
    main()

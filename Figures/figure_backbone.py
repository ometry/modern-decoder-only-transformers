"""Draw the complete decoder-only path with components and variables distinct."""

from flow_layout import CLEARANCE, FlowChart


def main() -> None:
    center, width = 195.0, 150.0
    chart = FlowChart(fit_width=True, fit_center_x=center)
    prompt = chart.variable(center, 0, 'Formatted prompt  "User: ... | Assistant:"')
    tokenizer = chart.component(center, chart.after(prompt), width, "Byte-level BPE tokenizer")
    ids = chart.variable(center, chart.after(tokenizer), r"Token IDs $x\in\mathbb{Z}^{T}$")
    embedding = chart.component(center, chart.after(ids), width, "Token embedding", r"Learned table $E$")
    vectors = chart.variable(center, chart.after(embedding), r"Token vectors $X^{(0)}\in\mathbb{R}^{T\times D}$")
    decoder = chart.component(center, chart.after(vectors), width, r"$L$ decoder blocks",
                              "Pre-norm attention + SwiGLU")
    residual = chart.variable(center, chart.after(decoder), r"Residual variable $X^{(L)}\in\mathbb{R}^{T\times D}$")
    norm = chart.component(center, chart.after(residual), width, "Final RMSNorm")
    normalized = chart.variable(center, chart.after(norm), r"$\mathrm{RMSNorm}(X^{(L)})\in\mathbb{R}^{T\times D}$")
    head = chart.component(center, chart.after(normalized), width, "Tied language-model head",
                           r"Learned projection $E^\top$")
    logits = chart.variable(center, chart.after(head), r"Logits $Z\in\mathbb{R}^{T\times N_v}$; use last row $z_T$")
    select = chart.component(center, chart.after(logits), width, "Select and append",
                             "Choose one subword ID")
    reply = chart.variable(center, chart.after(select), 'Detokenized reply grows:  "I am doing ..."')
    chain = (prompt, tokenizer, ids, embedding, vectors, decoder, residual,
             norm, normalized, head, logits, select, reply)
    for source, target in zip(chain, chain[1:]):
        chart.connect(source, target)

    # The appended ID re-enters the embedding table on the next decoding pass.
    return_x = 332.0
    chart.line(((select.right + CLEARANCE, select.y),
                (return_x, select.y), (return_x, embedding.y)))
    chart.arrow((return_x, embedding.y), (embedding.right + CLEARANCE, embedding.y))
    label = chart.variable(return_x, 0, "Next decoding step", bold_first=False, background=True)
    shift = (select.y + embedding.y) / 2 - label.y
    for artist in label.artists:
        artist.set_y(artist.get_position()[1] + shift)
    label.top += shift
    label.bottom += shift
    chart.save(__file__)


if __name__ == "__main__":
    main()

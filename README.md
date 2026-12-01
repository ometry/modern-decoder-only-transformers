# A Hands-On Introduction to Modern Decoder-Only Transformers

This project accompanies Yang He's [manuscript](Manuscript/main.pdf). The paper
follows one message from subword tokenization through embeddings, causal
self-attention, SwiGLU, and next-token generation. It then explains training,
verification, and the memory and computation trade-offs of efficient decoding.

The runnable example is a 370,848-parameter PyTorch decoder. It uses byte-level
BPE, pre-RMSNorm, RoPE, causal multi-head attention, and tied input and output
embeddings. Its six synthetic dialogues provide a controlled fitting check.
Equation-linked tests verify individual components and the full model.

## Run the example

The recorded environment uses Python 3.12. Create an isolated environment from
the project root, run the tests, and train the model on CPU.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r Code/requirements.txt
.venv/bin/python -m pytest Code/test_transformer.py -q
.venv/bin/python Code/example.py --device cpu
```

On Windows, use `.venv\Scripts\python.exe` in place of `.venv/bin/python`.
The default run trains for 300 updates and generates a continuation of
`Hello, how are you?`. The nominal validation split repeats the same dialogue
templates as the training split. See the paper's limitations and Appendix A
for the experiment and test details.

To repeat the five recorded seeds, write the results to a separate file.

```bash
.venv/bin/python Code/reproduce.py --output reproduced_metrics.csv
```

## Project layout

- [Manuscript](Manuscript/) contains the LaTeX source and compiled paper.
- [Figures](Figures/) contains the figures and the Python scripts that generate them.
- [References](References/references.bib) contains the bibliography.
- [Code](Code/) contains the decoder, corpus, tests, experiment records, and source packager.

Start with [example.py](Code/example.py) for the model, tokenizer, training, and
generation. Use [test_transformer.py](Code/test_transformer.py) to verify changes
and [reproducibility_metrics.csv](Code/reproducibility_metrics.csv) to compare
the recorded runs.

## Build the paper

With a TeX Live installation that includes the LaTeX packages used by the
manuscript, run the following from the project root.

```bash
make -C Manuscript
```

The build uses pdfLaTeX and BibTeX. The included figure PDFs are sufficient for
building the paper. To regenerate a figure, run its matching Python script,
for example `.venv/bin/python Figures/figure_parallel_heads.py`.

To build the self-contained source archive, run:

```bash
.venv/bin/python Code/package_arxiv.py
```

The archive is written to `Manuscript/arxiv_source.tar.gz`.

## Citation

Cite Yang He, *A Hands-On Introduction to Modern Decoder-Only Transformers*
(2026). Machine-readable citation metadata is in [CITATION.cff](CITATION.cff).

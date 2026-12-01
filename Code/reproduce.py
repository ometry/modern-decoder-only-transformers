"""Optionally repeat the miniature fitting check and record its losses."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch

from example import train


EXPECTED_REPLY = (
    "User: Hello, how are you?\n"
    "Assistant: I am doing well, thank you."
)


def run_seed(seed: int) -> tuple[list[tuple[int, float, float]], float, bool]:
    """Run the documented configuration once and check greedy generation."""
    args = SimpleNamespace(
        seed=seed,
        device="cpu",
        vocab_size=400,
        context_length=64,
        d_model=96,
        n_heads=4,
        n_layers=3,
        dropout=0.0,
        learning_rate=3e-3,
        steps=300,
        evaluate_every=25,
        evaluation_batches=10,
        batch_size=16,
    )
    started = perf_counter()
    model, tokenizer, device, history = train(args)
    prompt = torch.tensor(
        [tokenizer.encode("User: Hello, how are you?\nAssistant:").ids],
        dtype=torch.long,
        device=device,
    )
    generated = model.generate(prompt, 10, temperature=1.0, top_k=1)
    exact_reply = tokenizer.decode(generated[0].tolist()) == EXPECTED_REPLY
    return history, perf_counter() - started, exact_reply


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[3, 7, 11, 19, 23])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("reproducibility_metrics.csv"),
    )
    args = parser.parse_args()

    rows = []
    for seed in args.seeds:
        history, seconds, exact_reply = run_seed(seed)
        for step, train_loss, validation_loss in history:
            rows.append(
                (seed, step, train_loss, validation_loss, seconds, exact_reply)
            )

    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "seed",
                "step",
                "train_loss",
                "validation_loss",
                "runtime_seconds",
                "exact_reply",
            )
        )
        writer.writerows(rows)


if __name__ == "__main__":
    main()

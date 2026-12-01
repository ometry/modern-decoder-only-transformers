"""A miniature decoder: tokenization, model, training, and generation in one file.

Importing this module only defines its public functions and classes. Training
starts only when it is run as a script.
"""

from __future__ import annotations

import argparse
import csv
import random
from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


DIALOGUES = """User: Hello, how are you?
Assistant: I am doing well, thank you.
User: What does a language model do?
Assistant: It predicts the next token from the tokens that came before.
User: Why does word order matter?
Assistant: The same words in a different order can have a different meaning.
User: What does attention do?
Assistant: Attention lets each token retrieve useful information from earlier tokens.
User: Why is the mask needed?
Assistant: The mask keeps a prediction from seeing future tokens.
User: How does the model learn?
Assistant: It compares predictions with target tokens and updates its parameters.
"""

CORPUS = DIALOGUES * 64


UNKNOWN_TOKEN = "<unk>"


def train_tokenizer(text: str, vocab_size: int = 400) -> Tokenizer:
    """Train a fast, reversible tokenizer without implementing BPE ourselves."""
    if not text:
        raise ValueError("training text must not be empty")
    if vocab_size < len(pre_tokenizers.ByteLevel.alphabet()) + 1:
        raise ValueError("vocab_size must cover all byte values plus <unk>")

    tokenizer = Tokenizer(models.BPE(unk_token=UNKNOWN_TOKEN))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        show_progress=False,
        special_tokens=[UNKNOWN_TOKEN],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator([text], trainer=trainer)
    return tokenizer


@dataclass(frozen=True)
class DecoderConfig:
    """Dimensions and regularization choices for the decoder."""

    vocab_size: int = 256
    context_length: int = 64
    d_model: int = 96
    n_heads: int = 4
    n_layers: int = 3
    dropout: float = 0.1
    rope_base: float = 10_000.0
    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.vocab_size <= 0 or self.context_length <= 0:
            raise ValueError("vocab_size and context_length must be positive")
        if self.d_model <= 0 or self.n_heads <= 0 or self.n_layers <= 0:
            raise ValueError("model dimensions must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("the width of each attention head must be even for RoPE")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.rope_base <= 0 or self.rms_norm_eps <= 0:
            raise ValueError("rope_base and rms_norm_eps must be positive")


class RMSNorm(nn.Module):
    """Normalize a token by its root mean square, then apply a learned scale."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: Tensor) -> Tensor:
        mean_square = x.float().pow(2).mean(dim=-1, keepdim=True)
        normalized = x.float() * torch.rsqrt(mean_square + self.eps)
        # One feature scale broadcasts over every batch and position row.
        return normalized.to(dtype=x.dtype) * self.weight


class RotaryPositionEmbedding(nn.Module):
    """Apply position-dependent rotations to query and key feature pairs."""

    def __init__(self, head_dim: int, context_length: int, base: float = 10_000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        positions = torch.arange(context_length, dtype=torch.float32)
        inverse_frequencies = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        angles = torch.outer(positions, inverse_frequencies)
        self.register_buffer("cosines", angles.cos().view(1, 1, context_length, -1))
        self.register_buffer("sines", angles.sin().view(1, 1, context_length, -1))

    def _rotate(self, x: Tensor) -> Tensor:
        sequence_length = x.shape[-2]
        cosines = self.cosines[:, :, :sequence_length].to(dtype=x.dtype)
        sines = self.sines[:, :, :sequence_length].to(dtype=x.dtype)
        even, odd = x[..., 0::2], x[..., 1::2]
        rotated = torch.stack(
            (even * cosines - odd * sines, even * sines + odd * cosines),
            dim=-1,
        )
        return rotated.flatten(start_dim=-2)

    def forward(self, q: Tensor, k: Tensor) -> tuple[Tensor, Tensor]:
        return self._rotate(q), self._rotate(k)


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention whose mask prevents access to future tokens."""

    def __init__(self, config: DecoderConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads

        # Separate projections keep the query, key, and value construction visible.
        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.rope = RotaryPositionEmbedding(
            self.head_dim, config.context_length, base=config.rope_base
        )

        self.attention_dropout = nn.Dropout(config.dropout)
        self.attention_dropout_probability = config.dropout
        self.residual_dropout = nn.Dropout(config.dropout)
        mask = torch.ones(config.context_length, config.context_length, dtype=torch.bool).tril()
        self.register_buffer("causal_mask", mask.view(1, 1, config.context_length, config.context_length))

    def forward(
        self, x: Tensor, *, return_weights: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        batch_size, sequence_length, d_model = x.shape

        # [B,T,D] -> [B,T,H,Dh] -> [B,H,T,Dh]
        q = self.q_proj(x).view(batch_size, sequence_length, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(batch_size, sequence_length, self.n_heads, self.head_dim)
        v = self.v_proj(x).view(batch_size, sequence_length, self.n_heads, self.head_dim)
        q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
        q, k = self.rope(q, k)

        if return_weights:
            # This inspectable path mirrors the equations and exposes [B,H,T,T].
            scores = q @ k.transpose(-2, -1) / sqrt(self.head_dim)
            allowed = self.causal_mask[:, :, :sequence_length, :sequence_length]
            scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
            weights = F.softmax(scores.float(), dim=-1).to(dtype=scores.dtype)
            attended = self.attention_dropout(weights) @ v
        else:
            # Normal execution lets PyTorch select an optimized exact-attention kernel.
            attended = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.attention_dropout_probability if self.training else 0.0,
                is_causal=True,
            )

        # [B,H,T,Dh] -> [B,T,H,Dh] -> [B,T,D]
        attended = attended.transpose(1, 2).contiguous().view(batch_size, sequence_length, d_model)
        output = self.residual_dropout(self.out_proj(attended))
        if return_weights:
            return output, weights
        return output


class FeedForward(nn.Module):
    """A bias-free SwiGLU network applied independently at every position."""

    def __init__(self, config: DecoderConfig) -> None:
        super().__init__()
        # Three matrices at 8D/3 hidden width use about as many weights as a
        # conventional two-matrix D -> 4D -> D feed-forward network.
        hidden_dim = 8 * config.d_model // 3
        self.gate_proj = nn.Linear(config.d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(config.d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        gated = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.dropout(self.down_proj(gated))


class DecoderBlock(nn.Module):
    """A pre-normalized attention and feed-forward decoder block."""

    def __init__(self, config: DecoderConfig) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.d_model, config.rms_norm_eps)
        self.attention = CausalSelfAttention(config)
        self.feed_forward_norm = RMSNorm(config.d_model, config.rms_norm_eps)
        self.feed_forward = FeedForward(config)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attention(self.attention_norm(x))
        x = x + self.feed_forward(self.feed_forward_norm(x))
        return x


class TransformerDecoder(nn.Module):
    """A decoder that maps token IDs to next-token logits."""

    def __init__(self, config: DecoderConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(DecoderBlock(config) for _ in range(config.n_layers))
        self.final_norm = RMSNorm(config.d_model, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.apply(self._initialize_weights)
        # Input and output embeddings describe the same vocabulary.
        self.lm_head.weight = self.token_embedding.weight

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, token_ids: Tensor, targets: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        """Map [B,T] IDs to [B,T,vocab_size] logits and optional mean target loss."""
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [B,T]")
        batch_size, sequence_length = token_ids.shape
        if sequence_length > self.config.context_length:
            raise ValueError(
                f"sequence length {sequence_length} exceeds context length "
                f"{self.config.context_length}"
            )
        if targets is not None and targets.shape != token_ids.shape:
            raise ValueError("targets must have the same [B,T] shape as token_ids")

        x = self.embedding_dropout(self.token_embedding(token_ids))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.final_norm(x))

        loss = None
        if targets is not None:
            # Flatten the same batch/position axes in both arrays: each logit
            # row remains paired with its one-position-shifted target token.
            loss = F.cross_entropy(logits.reshape(batch_size * sequence_length, -1), targets.reshape(-1))
        return logits, loss

    def next_token_logits(self, token_ids: Tensor) -> Tensor:
        """Return the next-token logits for one unbatched prefix of shape [T]."""
        if token_ids.ndim != 1:
            raise ValueError("token_ids must have shape [T]")
        logits, _ = self(token_ids.unsqueeze(0))
        return logits[0, -1]

    @torch.no_grad()
    def generate(
        self,
        token_ids: Tensor,
        max_new_tokens: int,
        *,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> Tensor:
        """Append tokens autoregressively using temperature and optional filtering."""
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [B,T]")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if top_k is not None and not 1 <= top_k <= self.config.vocab_size:
            raise ValueError("top_k must be between 1 and vocab_size")
        if top_p is not None and not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")

        was_training = self.training
        self.eval()
        for _ in range(max_new_tokens):
            context = token_ids[:, -self.config.context_length :]
            logits, _ = self(context)
            next_logits = logits[:, -1, :] / temperature

            if top_k is not None:
                cutoff = torch.topk(next_logits, top_k, dim=-1).values[:, [-1]]
                next_logits = next_logits.masked_fill(next_logits < cutoff, float("-inf"))

            if top_p is not None and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_logits, descending=True, dim=-1)
                cumulative = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                remove = cumulative > top_p
                remove[:, 1:] = remove[:, :-1].clone()
                remove[:, 0] = False
                remove = torch.zeros_like(remove).scatter(1, sorted_indices, remove)
                next_logits = next_logits.masked_fill(remove, float("-inf"))

            probabilities = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
            token_ids = torch.cat((token_ids, next_token), dim=1)

        self.train(was_training)
        return token_ids

    def parameter_count(self) -> int:
        """Return the number of distinct trainable scalar parameters."""
        return sum(parameter.numel() for parameter in self.parameters())


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_batch(
    data: Tensor,
    batch_size: int,
    context_length: int,
    device: torch.device,
    generator: torch.Generator,
) -> tuple[Tensor, Tensor]:
    """Stack B sampled windows into input and target tensors of shape [B,T].

    Each window spans T+1 corpus IDs: its first T IDs are the input and its
    last T IDs are the targets, giving T supervised next-token predictions.
    Stacking adds a batch axis; it does not concatenate windows in time.
    """
    starts = torch.randint(
        0,
        len(data) - context_length,
        (batch_size,),
        generator=generator,
    )
    inputs = torch.stack([data[start : start + context_length] for start in starts])
    targets = torch.stack([data[start + 1 : start + context_length + 1] for start in starts])
    return inputs.to(device), targets.to(device)


@torch.no_grad()
def estimate_loss(
    model: TransformerDecoder,
    train_data: Tensor,
    validation_data: Tensor,
    batch_size: int,
    generator: torch.Generator,
    device: torch.device,
    batches: int = 10,
) -> tuple[float, float]:
    was_training = model.training
    model.eval()
    estimates = []
    for data in (train_data, validation_data):
        losses = []
        for _ in range(batches):
            inputs, targets = make_batch(
                data, batch_size, model.config.context_length, device, generator
            )
            _, loss = model(inputs, targets)
            assert loss is not None
            losses.append(loss.item())
        estimates.append(sum(losses) / len(losses))
    model.train(was_training)
    return estimates[0], estimates[1]


def train(
    args: argparse.Namespace,
) -> tuple[
    TransformerDecoder,
    Tokenizer,
    torch.device,
    list[tuple[int, float, float]],
]:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    # Keep optimization windows independent of evaluation. Otherwise changing
    # how often we report validation loss also changes the training trajectory.
    train_generator = torch.Generator().manual_seed(args.seed)
    evaluation_generator = torch.Generator().manual_seed(args.seed + 10_000)
    device = choose_device(args.device)

    tokenizer = train_tokenizer(CORPUS, vocab_size=args.vocab_size)
    all_data = torch.tensor(tokenizer.encode(CORPUS).ids, dtype=torch.long)
    split = int(0.9 * len(all_data))
    train_data, validation_data = all_data[:split], all_data[split:]

    config = DecoderConfig(
        vocab_size=tokenizer.get_vocab_size(),
        context_length=args.context_length,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
    )
    model = TransformerDecoder(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    history: list[tuple[int, float, float]] = []

    print(
        f"device={device} vocabulary={tokenizer.get_vocab_size()} "
        f"tokens={len(all_data):,} parameters={model.parameter_count():,}"
    )
    for step in range(args.steps + 1):
        if step % args.evaluate_every == 0 or step == args.steps:
            train_loss, validation_loss = estimate_loss(
                model,
                train_data,
                validation_data,
                args.batch_size,
                evaluation_generator,
                device,
                batches=args.evaluation_batches,
            )
            print(f"step={step:4d} train_loss={train_loss:.4f} validation_loss={validation_loss:.4f}")
            history.append((step, train_loss, validation_loss))
        if step == args.steps:
            break

        inputs, targets = make_batch(
            train_data, args.batch_size, config.context_length, device, train_generator
        )
        _, loss = model(inputs, targets)
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

    return model, tokenizer, device, history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--evaluate-every", type=int, default=25)
    parser.add_argument("--evaluation-batches", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--vocab-size", type=int, default=400)
    parser.add_argument("--context-length", type=int, default=64)
    parser.add_argument("--d-model", type=int, default=96)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--prompt", default="User: Hello, how are you?\nAssistant:")
    parser.add_argument("--new-tokens", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    parser.add_argument("--metrics-file", default="", help="optional CSV path for evaluated losses")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, tokenizer, device, history = train(args)
    if args.metrics_file:
        metrics_path = Path(args.metrics_file)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with metrics_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("step", "train_loss", "validation_loss"))
            writer.writerows(history)
    prompt = torch.tensor([tokenizer.encode(args.prompt).ids], dtype=torch.long, device=device)
    generated = model.generate(
        prompt,
        args.new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    print("\n--- sample ---")
    print(tokenizer.decode(generated[0].tolist()))


if __name__ == "__main__":
    main()

"""Focused correctness tests for the decoder implementation."""

import pytest
import torch

from example import (
    CausalSelfAttention,
    DecoderConfig,
    RMSNorm,
    RotaryPositionEmbedding,
    TransformerDecoder,
    make_batch,
    train_tokenizer,
)


def tiny_config(**changes: object) -> DecoderConfig:
    values = {
        "vocab_size": 17,
        "context_length": 8,
        "d_model": 16,
        "n_heads": 4,
        "n_layers": 2,
        "dropout": 0.0,
    }
    values.update(changes)
    return DecoderConfig(**values)


def test_model_dimension_must_split_evenly_across_heads() -> None:
    with pytest.raises(ValueError, match="divisible"):
        tiny_config(d_model=15)


def test_attention_weights_are_normalized_and_causal() -> None:
    torch.manual_seed(0)
    attention = CausalSelfAttention(tiny_config())
    inputs = torch.randn(2, 6, 16)

    outputs, weights = attention(inputs, return_weights=True)

    assert outputs.shape == (2, 6, 16)
    assert weights.shape == (2, 4, 6, 6)
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones(2, 4, 6))
    future_positions = torch.ones(6, 6, dtype=torch.bool).triu(diagonal=1)
    assert torch.count_nonzero(weights[:, :, future_positions]) == 0


def test_optimized_attention_matches_the_inspectable_equations() -> None:
    torch.manual_seed(9)
    attention = CausalSelfAttention(tiny_config()).eval()
    inputs = torch.randn(2, 6, 16)

    optimized = attention(inputs)
    inspectable, _ = attention(inputs, return_weights=True)

    torch.testing.assert_close(optimized, inspectable, rtol=1e-5, atol=1e-6)


def test_rmsnorm_normalizes_each_token_and_learns_a_scale() -> None:
    torch.manual_seed(5)
    norm = RMSNorm(16, eps=1e-8)
    inputs = torch.randn(2, 6, 16)

    outputs = norm(inputs)

    assert outputs.shape == inputs.shape
    torch.testing.assert_close(outputs.pow(2).mean(dim=-1), torch.ones(2, 6))
    assert norm.weight.requires_grad


def test_rmsnorm_shares_one_feature_scale_across_rows() -> None:
    norm = RMSNorm(4, eps=1e-8)
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([1.0, 2.0, 0.5, -1.0]))
    # Each row below has unit RMS, so its output is its elementwise product
    # with the same learned feature scale. Doubling a row changes no direction.
    rows = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, -1.0, 1.0, -1.0],
                         [0.0, 0.0, 0.0, 2.0]])
    inputs = torch.stack((rows, 2.0 * rows))
    expected_rows = torch.tensor([[1.0, 2.0, 0.5, -1.0], [1.0, -2.0, 0.5, 1.0],
                                  [0.0, 0.0, 0.0, -2.0]])

    torch.testing.assert_close(norm(inputs), torch.stack((expected_rows, expected_rows)))


def test_rope_preserves_vector_norms_and_changes_later_positions() -> None:
    torch.manual_seed(6)
    rope = RotaryPositionEmbedding(head_dim=4, context_length=8)
    queries = torch.randn(1, 2, 6, 4)
    keys = torch.randn(1, 2, 6, 4)

    rotated_queries, rotated_keys = rope(queries, keys)

    torch.testing.assert_close(rotated_queries.norm(dim=-1), queries.norm(dim=-1))
    torch.testing.assert_close(rotated_keys.norm(dim=-1), keys.norm(dim=-1))
    torch.testing.assert_close(rotated_queries[:, :, 0], queries[:, :, 0])
    assert not torch.allclose(rotated_queries[:, :, 1:], queries[:, :, 1:])


def test_rope_dot_products_depend_on_relative_position() -> None:
    torch.manual_seed(12)
    rope = RotaryPositionEmbedding(head_dim=4, context_length=8)
    # Hold content fixed while moving it across positions. A common shift of
    # the query and key must leave their compatibility score unchanged.
    queries = torch.randn(1, 2, 1, 4).expand(-1, -1, 8, -1)
    keys = torch.randn(1, 2, 1, 4).expand(-1, -1, 8, -1)
    rotated_queries, rotated_keys = rope(queries, keys)
    scores = rotated_queries @ rotated_keys.transpose(-2, -1)

    torch.testing.assert_close(scores[..., :-1, :-1], scores[..., 1:, 1:])


def test_stacked_windows_preserve_shifted_targets_and_loss_alignment() -> None:
    data = torch.arange(17)
    inputs, targets = make_batch(
        data, batch_size=3, context_length=6, device=torch.device("cpu"),
        generator=torch.Generator().manual_seed(14),
    )
    assert inputs.shape == targets.shape == (3, 6)
    torch.testing.assert_close(targets, inputs + 1)
    torch.testing.assert_close(inputs[:, 1:], targets[:, :-1])

    model = TransformerDecoder(tiny_config()).eval()
    logits, loss = model(inputs, targets)
    # Select the ground-truth log probability at each (batch, position), then
    # average. This catches flattening or target-shift mistakes in the loss.
    target_log_probabilities = logits.log_softmax(dim=-1).gather(
        dim=-1, index=targets.unsqueeze(-1)
    )
    assert loss is not None
    torch.testing.assert_close(loss, -target_log_probabilities.mean())


def test_future_tokens_cannot_change_earlier_logits() -> None:
    torch.manual_seed(1)
    model = TransformerDecoder(tiny_config()).eval()
    original = torch.tensor([[1, 2, 3, 4, 5, 6]])
    changed_future = torch.tensor([[1, 2, 3, 9, 10, 11]])

    original_logits, _ = model(original)
    changed_logits, _ = model(changed_future)

    torch.testing.assert_close(original_logits[:, :3], changed_logits[:, :3])


def test_loss_backpropagates_to_the_embeddings() -> None:
    torch.manual_seed(2)
    model = TransformerDecoder(tiny_config())
    inputs = torch.randint(0, model.config.vocab_size, (3, 7))
    targets = torch.randint(0, model.config.vocab_size, (3, 7))

    logits, loss = model(inputs, targets)
    assert logits.shape == (3, 7, model.config.vocab_size)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()

    gradient = model.token_embedding.weight.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert torch.count_nonzero(gradient) > 0


def test_tiny_training_problem_can_be_overfit() -> None:
    torch.manual_seed(3)
    model = TransformerDecoder(tiny_config(vocab_size=8, context_length=4, n_layers=1))
    inputs = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5]])
    targets = torch.tensor([[1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6]])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.03, weight_decay=0.0)

    _, initial_loss = model(inputs, targets)
    assert initial_loss is not None
    for _ in range(80):
        _, loss = model(inputs, targets)
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    _, final_loss = model(inputs, targets)

    assert final_loss is not None
    assert final_loss.item() < 0.1
    assert final_loss.item() < initial_loss.item() / 10


def test_generation_appends_valid_token_ids() -> None:
    torch.manual_seed(4)
    model = TransformerDecoder(tiny_config()).eval()
    prompt = torch.tensor([[1, 2, 3]])

    next_logits = model.next_token_logits(prompt[0])
    assert next_logits.shape == (model.config.vocab_size,)

    generated = model.generate(prompt, 5, temperature=0.8, top_k=5, top_p=0.9)

    assert generated.shape == (1, 8)
    assert generated.min() >= 0
    assert generated.max() < model.config.vocab_size


def test_subword_tokenizer_is_reversible_on_its_training_text() -> None:
    text = "A small model models smaller pieces.\n"
    tokenizer = train_tokenizer(text * 4, vocab_size=300)

    token_ids = tokenizer.encode(text).ids

    assert tokenizer.decode(token_ids) == text


def test_subword_learning_combines_characters() -> None:
    text = "transform transformer transforming transform"
    tokenizer = train_tokenizer(text * 4, vocab_size=300)

    pieces = tokenizer.encode("transformer").tokens

    assert any(len(piece) > 1 for piece in pieces)

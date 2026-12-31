import pytest
import torch

from llm.attention import SelfAttention, MultiHeadAttention
from llm.embeddings import EmbeddingLayer
from llm.transformer import FeedForward, TransformerBlock
from llm.model import GPT
from llm.tokenizer import Tokenizer


def test_self_attention_shape():
    model = SelfAttention(8)
    x = torch.randn(2, 5, 8)

    output = model(x)

    assert output.shape == (2, 5, 8)


def test_multihead_attention_shape():
    model = MultiHeadAttention(8, 2)
    x = torch.randn(2, 5, 8)

    output = model(x)

    assert output.shape == (2, 5, 8)


def test_causal_masking():
    torch.manual_seed(42)

    model = MultiHeadAttention(8, 2)
    model.eval()

    x1 = torch.randn(1, 5, 8)
    x2 = x1.clone()

    # Change future tokens only.
    x2[:, 3:, :] = torch.randn(1, 2, 8)

    with torch.no_grad():
        out1 = model(x1)
        out2 = model(x2)

    # Earlier positions must not depend on future tokens.
    torch.testing.assert_close(out1[:, :3], out2[:, :3])


def test_embedding_shape():
    model = EmbeddingLayer(100, 8, 20)
    tokens = torch.randint(0, 100, (2, 10))

    output = model(tokens)

    assert output.shape == (2, 10, 8)


def test_feedforward_shape():
    model = FeedForward(8, 32)
    x = torch.randn(2, 5, 8)

    output = model(x)

    assert output.shape == (2, 5, 8)


def test_transformer_block_shape():
    model = TransformerBlock(8, 2, 32)
    x = torch.randn(2, 5, 8)

    output = model(x)

    assert output.shape == (2, 5, 8)


def test_gpt_output_shape():
    model = GPT(
        vocab_size=100,
        embedding_dim=64,
        num_heads=4,
        hidden_dim=256,
        num_layers=2,
        max_sequence_length=128
    )

    tokens = torch.randint(0, 100, (2, 10))

    logits = model(tokens)

    assert logits.shape == (2, 10, 100)


def test_gpt_backward():
    model = GPT(100, 64, 4, 256, 2, 128)

    tokens = torch.randint(0, 100, (2, 10))
    targets = torch.randint(0, 100, (2, 10))

    logits = model(tokens)

    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, 100),
        targets.reshape(-1)
    )

    loss.backward()

    assert torch.isfinite(loss)
    assert model.lm_head.weight.grad is not None


def test_tokenizer_roundtrip():
    tokenizer = Tokenizer(num_merges=100)

    tokenizer.fit("low lower lowest lowly")

    text = "lower lowest lowly"

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    assert decoded == text
    assert len(encoded) > 0


def test_invalid_attention_dimensions():
    with pytest.raises(ValueError):
        MultiHeadAttention(10, 3)
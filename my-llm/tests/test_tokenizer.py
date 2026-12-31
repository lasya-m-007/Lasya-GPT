
import pytest

from llm.tokenizer import Tokenizer


def test_tokenizer_training():
    tokenizer = Tokenizer(num_merges=100)

    tokenizer.fit("low lower lowest lowly")

    assert tokenizer.vocab_size() > 0


def test_tokenizer_roundtrip():
    tokenizer = Tokenizer(num_merges=100)

    tokenizer.fit("low lower lowest lowly")

    text = "lower lowest lowly"

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    assert decoded == text
    assert len(encoded) > 0


def test_tokenizer_save_load(tmp_path):
    tokenizer = Tokenizer(num_merges=100)

    tokenizer.fit("low lower lowest lowly")

    path = tmp_path / "tokenizer.json"

    tokenizer.save(str(path))

    loaded = Tokenizer()
    loaded.load(str(path))

    text = "lower lowest"

    assert loaded.decode(loaded.encode(text)) == text


def test_untrained_tokenizer_raises_error():
    tokenizer = Tokenizer()

    with pytest.raises(RuntimeError):
        tokenizer.encode("hello")

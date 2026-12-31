from dataclasses import dataclass, asdict


@dataclass
class GPTConfig:
    vocab_size: int = 8000

    # Architecture
    embedding_dim: int = 320
    num_heads: int = 10
    hidden_dim: int = 1280
    num_layers: int = 4
    max_sequence_length: int = 128

    # Training
    batch_size: int = 32
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    max_steps: int = 2000
    eval_interval: int = 200
    eval_batches: int = 20

    seed: int = 42

    def validate(self):
        assert self.embedding_dim % self.num_heads == 0
        assert self.vocab_size > 0
        assert self.max_sequence_length > 0
        assert self.batch_size > 0
        assert self.learning_rate > 0
        assert self.max_steps > 0

    def to_dict(self):
        return asdict(self)
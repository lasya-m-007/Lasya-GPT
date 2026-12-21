
import torch
import torch.nn as nn

from llm.embeddings import EmbeddingLayer
from llm.transformer import TransformerBlock


class GPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim,
        num_heads,
        hidden_dim,
        num_layers,
        max_sequence_length
    ):
        super().__init__()

        # 1. Token and positional embeddings
        self.embedding = EmbeddingLayer(
            vocab_size,
            embedding_dim,
            max_sequence_length
        )

        # 2. Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                embedding_dim,
                num_heads,
                hidden_dim
            )
            for _ in range(num_layers)
        ])

        # 3. Final LayerNorm
        self.final_norm = nn.LayerNorm(embedding_dim)

        # 4. Language modelling head
        self.lm_head = nn.Linear(embedding_dim, vocab_size)

    def forward(self, token_ids):

        # 1. Generate embeddings
        X = self.embedding(token_ids)

        # 2. Pass through Transformer blocks
        for block in self.blocks:
            X = block(X)

        # 3. Apply final normalisation
        X = self.final_norm(X)

        # 4. Generate vocabulary logits
        logits = self.lm_head(X)

        return logits

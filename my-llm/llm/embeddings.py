
import torch
import torch.nn as nn


class EmbeddingLayer(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim,
        max_sequence_length
    ):
        super().__init__()

        # Convert token IDs into numerical vectors
        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        # Give each position in the sequence a vector
        self.position_embedding = nn.Embedding(
            max_sequence_length,
            embedding_dim
        )

    def forward(self, token_ids):
        # Get the sequence length
        sequence_length = token_ids.shape[1]

        # Create position IDs: 0, 1, 2, ...
        positions = torch.arange(
            sequence_length,
            device=token_ids.device
        )

        # Look up token vectors
        token_vectors = self.token_embedding(token_ids)

        # Look up position vectors
        position_vectors = self.position_embedding(positions)

        # Combine token and position information
        X = token_vectors + position_vectors

        return X

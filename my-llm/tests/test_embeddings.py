
import torch

from llm.embeddings import EmbeddingLayer

# Our vocabulary has 5 tokens
vocab_size = 5

# Each token gets a vector of 8 numbers
embedding_dim = 8

# Maximum sequence length
max_sequence_length = 10

# Create the embedding layer
embedding_layer = EmbeddingLayer(
    vocab_size,
    embedding_dim,
    max_sequence_length
)

# Example token IDs
token_ids = torch.tensor([
    [4, 1, 2, 4, 3]
])

# Pass token IDs through the embedding layer
output = embedding_layer(token_ids)

print("Input shape:", token_ids.shape)
print("Output shape:", output.shape)
print("Output:", output)


print("\nToken embeddings:")
print(embedding_layer.token_embedding(token_ids))

print("\nPosition embeddings:")

positions = torch.arange(
    token_ids.shape[1]
)

print(embedding_layer.position_embedding(positions))

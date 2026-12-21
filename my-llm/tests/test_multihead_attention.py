import torch
from llm.attention import MultiHeadAttention

attention = MultiHeadAttention(
    embedding_dim=8,
    num_heads=2
)

X = torch.randn(2, 5, 8)

output = attention(X)

print("Input shape:", X.shape)
print("Output shape:", output.shape)

import torch
from llm.attention import SelfAttention

# Create self-attention layer
embedding_dim = 8
attention = SelfAttention(embedding_dim)

# Create sample input
X = torch.randn(2, 5, 8)

# Run attention
output = attention(X)

# Display shapes
print("Input shape:", X.shape)
print("Output shape:", output.shape)

import torch
from llm.attention import SelfAttention

attention = SelfAttention(8)

X = torch.randn(2, 5, 8)

output, weights = attention(X)

print("Output shape:", output.shape)
import torch
from llm.transformer import FeedForward

model = FeedForward(embedding_dim=8, hidden_dim=32)

X = torch.randn(2, 5, 8)
output = model(X)

print("Input shape:", X.shape)
print("Output shape:", output.shape)
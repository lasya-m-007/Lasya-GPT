
import torch
from llm.transformer import TransformerBlock

model = TransformerBlock(
    embedding_dim=8,
    num_heads=2,
    hidden_dim=32
)

X = torch.randn(2, 5, 8)
output = model(X)

print("Input shape:", X.shape)
print("Output shape:", output.shape)

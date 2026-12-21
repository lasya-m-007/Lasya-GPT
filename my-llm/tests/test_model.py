
import torch
from llm.model import GPT

# 1. Create the GPT model
model = GPT(
    vocab_size=100,
    embedding_dim=64,
    num_heads=4,
    hidden_dim=256,
    num_layers=2,
    max_sequence_length=128
)

# 2. Create sample token IDs
token_ids = torch.randint(0, 100, (2, 10))

# 3. Pass token IDs through GPT
logits = model(token_ids)

# 4. Print input and output shapes
print("Input shape:", token_ids.shape)
print("Output shape:", logits.shape)

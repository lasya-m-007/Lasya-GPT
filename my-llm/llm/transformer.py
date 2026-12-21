
import torch
import torch.nn as nn
from llm.attention import MultiHeadAttention

class FeedForward(nn.Module):
    def __init__(self, embedding_dim, hidden_dim):
        super().__init__()

        self.linear1 = nn.Linear(embedding_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, embedding_dim)
        self.activation = nn.GELU()

    def forward(self, X):
        hidden = self.linear1(X)
        activated = self.activation(hidden)
        output = self.linear2(activated)

        return output



class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim, num_heads, hidden_dim):
        super().__init__()

        # 1. Multi-head attention
        self.attention = MultiHeadAttention(embedding_dim, num_heads)

        # 2. Feed-forward network
        self.feed_forward = FeedForward(embedding_dim, hidden_dim)

        # 3. First LayerNorm
        self.norm1 = nn.LayerNorm(embedding_dim)

        # 4. Second LayerNorm
        self.norm2 = nn.LayerNorm(embedding_dim)

    def forward(self, X):
        attention_output = self.attention(X)
        X = self.norm1(X + attention_output)

        feedforward_output = self.feed_forward(X)
        X = self.norm2(X + feedforward_output)

        return X

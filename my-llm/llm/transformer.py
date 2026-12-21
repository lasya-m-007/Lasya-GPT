
import torch
import torch.nn as nn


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

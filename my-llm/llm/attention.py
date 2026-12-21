
import torch
import torch.nn as nn


class SelfAttention(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()

        self.embedding_dim = embedding_dim

        self.query_layer = nn.Linear(embedding_dim, embedding_dim)
        self.key_layer = nn.Linear(embedding_dim, embedding_dim)
        self.value_layer = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, X):
        Q = self.query_layer(X)
        K = self.key_layer(X)
        V = self.value_layer(X)

        scores = torch.matmul(Q, K.transpose(-2, -1))
        scores = scores / (self.embedding_dim ** 0.5)

        mask = torch.tril(torch.ones(
            X.shape[1], X.shape[1],
                device = X.device
        ))

        scores = scores.masked_fill(mask == 0, float('-inf'))
        attention_weights = torch.softmax(scores, dim=-1)

        output = torch.matmul(attention_weights, V)

        return output

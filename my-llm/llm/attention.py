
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


class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")

        self.query_layer = nn.Linear(embedding_dim, embedding_dim)
        self.key_layer = nn.Linear(embedding_dim, embedding_dim)
        self.value_layer = nn.Linear(embedding_dim, embedding_dim)

        self.output_layer = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, X):
        Q = self.query_layer(X)
        K = self.key_layer(X)
        V = self.value_layer(X)

        Q = Q.view(X.shape[0], X.shape[1], self.num_heads, self.head_dim)
        K = K.view(X.shape[0], X.shape[1], self.num_heads, self.head_dim)
        V = V.view(X.shape[0], X.shape[1], self.num_heads, self.head_dim)

        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1))
        scores = scores / (self.head_dim ** 0.5)

        mask = torch.tril(
            torch.ones(
                X.shape[1],
                X.shape[1],
                device=X.device,
                dtype=torch.bool
            )
        )

        scores = scores.masked_fill(mask == 0, float('-inf'))

        attention_weights = torch.softmax(scores, dim=-1)

        head_outputs = torch.matmul(attention_weights, V)

        head_outputs = head_outputs.transpose(1, 2)
        head_outputs = head_outputs.contiguous()

        head_outputs = head_outputs.view(
            X.shape[0],
            X.shape[1],
            self.embedding_dim
        )

        output = self.output_layer(head_outputs)

        return output

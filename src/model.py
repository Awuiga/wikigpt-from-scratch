import math

import torch
import torch.nn as nn
import torch.nn.functional as F

class VectorizedMultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads):
        super().__init__()

        self.num_heads = num_heads
        self.head_size = embedding_dim // num_heads
        self.query = nn.Linear(embedding_dim, self.head_size * num_heads, bias = False)
        self.key = nn.Linear(embedding_dim, self.head_size * num_heads, bias = False)
        self.value = nn.Linear(embedding_dim, self.head_size * num_heads, bias = False)
        self.projection = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x):
        B, T, C = x.shape
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        q = q.reshape(B, T, self.num_heads, self.head_size)
        k = k.reshape(B, T, self.num_heads, self.head_size)
        v = v.reshape(B, T, self.num_heads, self.head_size)

        q = q.transpose(2, 1)
        k = k.transpose(2, 1)
        v = v.transpose(2, 1)

        scores = (q  @ (k.transpose(-1, -2))) / math.sqrt(self.head_size)
        square_tensor = torch.ones(T, T, device = x.device)
        mask = torch.tril(square_tensor)
        scores = scores.masked_fill(mask == 0, float('-inf'))
        weights = F.softmax(scores, dim = -1)
        out = weights @ v
        out = out.transpose(2, 1)
        out = out.reshape(B, T, self.num_heads * self.head_size)
        out = self.projection(out)
        return out

class SDPAMultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads):
        super().__init__()

        self.num_head = num_heads
        self.head_size = embedding_dim // num_heads
        self.query = nn.Linear(
            embedding_dim,
            self.head_size * num_heads,
            bias = False
        )
        self.key = nn.Linear(
            embedding_dim,
            self.head_size * num_heads,
            bias = False
        )
        self.value = nn.Linear(
            embedding_dim,
            self.head_size * num_heads,
            bias = False
            )
        self.projection = nn.Linear(
            embedding_dim,
            embedding_dim
        )

    def forward(self, x):
        B, T, C = x.shape
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        q = q.reshape(B, T, self.num_head, self.head_size)
        k = k.reshape(B, T, self.num_head, self.head_size)
        v = v.reshape(B, T, self.num_head, self.head_size)

        q = q.transpose(2, 1)
        k = k.transpose(2, 1)
        v = v.transpose(2, 1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal = True)
        out = out.transpose(1, 2)
        out = out.reshape(B, T, C)
        out = self.projection(out)
        return out

class FeedForward(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()

        self.fc1 = nn.Linear(embedding_dim, embedding_dim * 4)
        self.fc2 = nn.Linear(embedding_dim * 4, embedding_dim)

    def forward(self, x):
        fc1 = self.fc1(x)
        fc1_gelu = F.gelu(fc1)
        fc2 = self.fc2(fc1_gelu)
        return fc2

class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim, num_heads, use_sdpa):
        super().__init__()

        if use_sdpa:
            self.attention = SDPAMultiHeadAttention(
                embedding_dim,
                num_heads
            )
        else:
            self.attention = VectorizedMultiHeadAttention(
                embedding_dim,
                num_heads
            )

        self.ffn = FeedForward(embedding_dim)
        self.ln1 = nn.LayerNorm(embedding_dim)
        self.ln2 = nn.LayerNorm(embedding_dim)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x

class LanguageModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim,
        block_size,
        num_heads,
        num_layers,
        use_sdpa = True
        ):
        super().__init__()

        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embeddings = nn.Embedding(block_size, embedding_dim)
        self.blocks = nn.ModuleList([
            TransformerBlock(embedding_dim, num_heads, use_sdpa)
            for _ in range(num_layers)
        ])

        self.ln_f = nn.LayerNorm(embedding_dim)
        self.lm_head = nn.Linear(embedding_dim, vocab_size)

    def forward(self, input_ids):
        B, T = input_ids.shape
        token_embeddings = self.token_embedding(input_ids)
        positions = torch.arange(T, device = input_ids.device)
        position_embeddings = self.position_embeddings(positions)
        x = position_embeddings + token_embeddings
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits

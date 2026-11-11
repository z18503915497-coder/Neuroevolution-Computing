# -*- coding: utf-8 -*-
"""Small pre-norm Transformer encoder for Lab 3 sequence tasks."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .positional import PositionModule, build_position_module


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d: int, heads: int, backend: str = "math"):
        super().__init__()
        if d % heads != 0:
            raise ValueError("d must be divisible by heads")
        self.d = int(d)
        self.heads = int(heads)
        self.head_dim = self.d // self.heads
        self.backend = str(backend).lower()
        if self.backend not in {"math", "sdpa"}:
            raise ValueError(f"unknown attention backend: {backend}")
        self.qkv = nn.Linear(self.d, 3 * self.d, bias=True)
        self.out_proj = nn.Linear(self.d, self.d, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        position_module: PositionModule | None = None,
        store_attention: bool = False,
    ):
        batch, length, _ = x.shape
        qkv = self.qkv(x)
        q, k, v = torch.chunk(qkv, 3, dim=-1)
        q = q.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        if position_module is not None:
            q, k = position_module.apply_rotary(q, k, positions)
        if self.backend == "sdpa":
            if store_attention:
                raise ValueError("sdpa backend does not expose attention weights; use math")
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False)
            weights = None
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if mask is not None:
                scores = scores + mask
            weights = torch.softmax(scores, dim=-1)
            y = torch.matmul(weights, v)
        y = y.transpose(1, 2).contiguous().view(batch, length, self.d)
        return self.out_proj(y), weights


class TransformerBlock(nn.Module):
    def __init__(self, d: int, heads: int, mlp_ratio: int = 2, backend: str = "math"):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = MultiHeadSelfAttention(d, heads, backend=backend)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, mlp_ratio * d),
            nn.GELU(),
            nn.Linear(mlp_ratio * d, d),
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        position_module: PositionModule | None = None,
        store_attention: bool = False,
    ):
        attended, weights = self.attn(
            self.ln1(x),
            mask=mask,
            positions=positions,
            position_module=position_module,
            store_attention=store_attention,
        )
        x = x + attended
        x = x + self.mlp(self.ln2(x))
        return x, weights


class SequenceTransformer(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int,
        num_classes: int,
        d: int = 128,
        heads: int = 4,
        depth: int = 4,
        mlp_ratio: int = 2,
        max_len: int = 256,
        position_mode: str = "learned",
        position_rule: str = "P2",
        attention_backend: str = "math",
        seed: int = 0,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.num_classes = int(num_classes)
        self.d = int(d)
        self.heads = int(heads)
        self.depth = int(depth)
        self.mlp_ratio = int(mlp_ratio)
        self.max_len = int(max_len)
        self.position_mode = str(position_mode).lower()
        self.position_rule = str(position_rule).upper()
        self.attention_backend = str(attention_backend).lower()
        self.token_embedding = nn.Embedding(self.vocab_size, self.d)
        self.position = build_position_module(
            self.position_mode,
            d=self.d,
            max_len=self.max_len,
            rule=self.position_rule,
            seed=seed,
            head_dim=self.d // self.heads,
        )
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(self.d, self.heads, mlp_ratio=self.mlp_ratio, backend=self.attention_backend)
                for _ in range(self.depth)
            ]
        )
        self.ln_f = nn.LayerNorm(self.d)
        self.head = nn.Linear(self.d, self.num_classes)

    def forward(
        self,
        tokens: torch.LongTensor,
        positions: torch.LongTensor | None = None,
        mask: torch.Tensor | None = None,
        return_attention: bool = False,
    ):
        length = tokens.shape[1]
        if positions is None:
            positions = torch.arange(length, device=tokens.device, dtype=torch.long)
        x = self.token_embedding(tokens)
        x = self.position(x, positions)
        attentions = []
        for block in self.blocks:
            x, weights = block(
                x,
                mask=mask,
                positions=positions,
                position_module=self.position,
                store_attention=return_attention,
            )
            if return_attention:
                attentions.append(weights)
        x = self.ln_f(x)
        logits = self.head(x)
        if return_attention:
            return logits, attentions
        return logits

    def forward_features(self, tokens: torch.LongTensor, positions: torch.LongTensor | None = None):
        length = tokens.shape[1]
        if positions is None:
            positions = torch.arange(length, device=tokens.device, dtype=torch.long)
        x = self.token_embedding(tokens)
        x = self.position(x, positions)
        for block in self.blocks:
            x, _ = block(x, positions=positions, position_module=self.position)
        return self.ln_f(x)

    def describe(self) -> dict:
        return {
            "name": "sequence_transformer",
            "d": self.d,
            "heads": self.heads,
            "depth": self.depth,
            "mlp_ratio": self.mlp_ratio,
            "max_len": self.max_len,
            "position": self.position.describe(),
            "attention_backend": self.attention_backend,
            "causal_mask": False,
            "padding": False,
        }

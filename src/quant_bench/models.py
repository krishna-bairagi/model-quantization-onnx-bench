"""Self-contained PyTorch MLP and Transformer models for quantization & ONNX benchmarking."""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

ModelArch = Literal["transformer", "mlp"]


class BenchmarkMLP(nn.Module):
    """Multi-layer perceptron classifier with LayerNorm and GELU activations."""

    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 512,
        num_classes: int = 16,
        num_hidden_layers: int = 4,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = input_dim
        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.GELU())
            in_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.classifier(features)


class MultiHeadSelfAttention(nn.Module):
    """Explicit Q/K/V/O `nn.Linear` multi-head self-attention (quantization & ONNX friendly)."""

    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape

        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn_weights = F.softmax(attn_scores, dim=-1)
        context = torch.matmul(attn_weights, v)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        return self.out_proj(context)


class TransformerEncoderBlock(nn.Module):
    """Pre-norm Transformer encoder block with explicit linear projections."""

    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim=embed_dim, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        ffn_out = self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x + ffn_out


class BenchmarkTransformer(nn.Module):
    """Compact Transformer encoder classifier for sequence feature inputs `[B, S, D]`."""

    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 4,
        ffn_dim: int = 1024,
        num_layers: int = 3,
        num_classes: int = 16,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(embed_dim, embed_dim)
        self.blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(embed_dim=embed_dim, num_heads=num_heads, ffn_dim=ffn_dim)
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)
        pooled = self.final_norm(h).mean(dim=1)
        return self.classifier(pooled)


def build_benchmark_model(
    arch: ModelArch = "transformer",
    batch_size: int = 16,
    seq_len: int = 32,
    seed: int = 42,
) -> tuple[nn.Module, torch.Tensor]:
    """Build a deterministic benchmark model and matching sample input tensor.

    Args:
        arch: Architecture name (`"transformer"` or `"mlp"`).
        batch_size: Sample input batch size.
        seq_len: Sequence length (used for `"transformer"`).
        seed: Random seed for reproducible weights and input tensors.

    Returns:
        Tuple of `(model_in_eval_mode, sample_input_tensor)`.
    """
    generator = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)

    if arch == "transformer":
        model: nn.Module = BenchmarkTransformer(
            embed_dim=256,
            num_heads=4,
            ffn_dim=1024,
            num_layers=3,
            num_classes=16,
        )
        sample_input = torch.randn((batch_size, seq_len, 256), generator=generator)
    elif arch == "mlp":
        model = BenchmarkMLP(
            input_dim=256,
            hidden_dim=512,
            num_classes=16,
            num_hidden_layers=4,
        )
        sample_input = torch.randn((batch_size, 256), generator=generator)
    else:
        raise ValueError(f"Unsupported architecture: {arch!r}. Expected 'transformer' or 'mlp'.")

    model.eval()
    return model, sample_input

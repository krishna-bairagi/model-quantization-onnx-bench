"""Weight quantization, 4-bit packing, quantized linear modules, and error diagnostics."""

from __future__ import annotations

import copy
import fnmatch
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict

Int8Granularity = Literal["per_tensor", "per_channel"]
QuantizationMethod = Literal["int8_per_tensor", "int8_per_channel", "int4_group"]

_INT8_QMAX = 127
_INT4_QMAX = 7
_INT4_SIGN_OFFSET = 8
_SCALE_EPS = 1e-8


class QuantizationErrorMetrics(BaseModel):
    """Weight reconstruction quality metrics comparing FP32 vs dequantized weights."""

    model_config = ConfigDict(frozen=True)

    mse: float
    rmse: float
    max_abs_error: float
    cosine_similarity: float
    sqnr_db: float


def compute_weight_error(
    fp32_weight: torch.Tensor,
    recon_weight: torch.Tensor,
) -> QuantizationErrorMetrics:
    """Compute reconstruction error and SQNR (dB) between FP32 and dequantized weights.

    Args:
        fp32_weight: Original floating-point tensor.
        recon_weight: Reconstructed (dequantized) tensor of identical shape.

    Returns:
        QuantizationErrorMetrics with MSE, RMSE, max abs error, cosine similarity, and SQNR (dB).
    """
    if fp32_weight.shape != recon_weight.shape:
        raise ValueError(
            f"Shape mismatch: fp32_weight={tuple(fp32_weight.shape)} vs "
            f"recon_weight={tuple(recon_weight.shape)}"
        )

    orig = fp32_weight.detach().to(torch.float64).reshape(-1)
    recon = recon_weight.detach().to(torch.float64).reshape(-1)
    diff = orig - recon

    mse = float(torch.mean(diff * diff).item())
    rmse = math.sqrt(mse)
    max_abs_error = float(torch.max(torch.abs(diff)).item()) if orig.numel() > 0 else 0.0

    orig_norm = float(torch.linalg.vector_norm(orig).item())
    recon_norm = float(torch.linalg.vector_norm(recon).item())
    if orig_norm == 0.0 and recon_norm == 0.0:
        cosine_similarity = 1.0
    elif orig_norm == 0.0 or recon_norm == 0.0:
        cosine_similarity = 0.0
    else:
        cosine_similarity = float(torch.dot(orig, recon).item() / (orig_norm * recon_norm))
        cosine_similarity = max(-1.0, min(1.0, cosine_similarity))

    signal_power = float(torch.mean(orig * orig).item())
    if mse == 0.0:
        sqnr_db = float("inf") if signal_power > 0.0 else 0.0
    elif signal_power == 0.0:
        sqnr_db = float("-inf")
    else:
        sqnr_db = 10.0 * math.log10(signal_power / mse)

    return QuantizationErrorMetrics(
        mse=mse,
        rmse=rmse,
        max_abs_error=max_abs_error,
        cosine_similarity=cosine_similarity,
        sqnr_db=sqnr_db,
    )


@dataclass(frozen=True)
class QuantizedInt8Tensor:
    """Container for symmetric INT8 quantized weights and scale factors."""

    qweight: torch.Tensor
    scale: torch.Tensor
    granularity: Int8Granularity
    channel_dim: int = 0

    @property
    def nbytes(self) -> int:
        """Total byte footprint of quantized weights plus scale factors."""
        return (
            self.qweight.numel() * self.qweight.element_size()
            + self.scale.numel() * self.scale.element_size()
        )


class SymmetricInt8Quantizer:
    """Symmetric INT8 weight quantizer supporting per-tensor and per-channel scaling."""

    def __init__(
        self,
        granularity: Int8Granularity = "per_channel",
        channel_dim: int = 0,
    ) -> None:
        if granularity not in ("per_tensor", "per_channel"):
            raise ValueError(f"Unsupported granularity: {granularity!r}")
        self.granularity: Int8Granularity = granularity
        self.channel_dim = channel_dim

    def quantize(self, weight: torch.Tensor) -> QuantizedInt8Tensor:
        """Quantize an FP32/FP16 tensor into symmetric INT8 (`[-127, 127]`)."""
        w = weight.detach().to(torch.float32)

        if self.granularity == "per_tensor":
            abs_max = w.abs().amax().reshape(1)
        else:
            if w.ndim == 0:
                abs_max = w.abs().reshape(1)
            else:
                reduce_dims = tuple(i for i in range(w.ndim) if i != self.channel_dim)
                abs_max = w.abs().amax(dim=reduce_dims, keepdim=True) if reduce_dims else w.abs()

        scale = torch.clamp(abs_max / float(_INT8_QMAX), min=_SCALE_EPS).to(torch.float32)
        qweight = torch.clamp(torch.round(w / scale), -_INT8_QMAX, _INT8_QMAX).to(torch.int8)

        return QuantizedInt8Tensor(
            qweight=qweight,
            scale=scale,
            granularity=self.granularity,
            channel_dim=self.channel_dim,
        )

    def dequantize(
        self,
        qtensor: QuantizedInt8Tensor,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Reconstruct floating-point weights from a QuantizedInt8Tensor."""
        return (qtensor.qweight.to(torch.float32) * qtensor.scale.to(torch.float32)).to(dtype)

    def quantize_dequantize(self, weight: torch.Tensor) -> torch.Tensor:
        """Convenience round-trip quantize followed by dequantize."""
        return self.dequantize(self.quantize(weight), dtype=weight.dtype)


class QuantizedLinear(nn.Module):
    """Memory-compressed linear layer backed by INT8 weights and FP32 scales."""

    qweight: torch.Tensor
    scale: torch.Tensor
    bias: torch.Tensor | None

    def __init__(
        self,
        in_features: int,
        out_features: int,
        qweight: torch.Tensor,
        scale: torch.Tensor,
        bias: torch.Tensor | None = None,
        granularity: Int8Granularity = "per_channel",
    ) -> None:
        super().__init__()
        if qweight.dtype != torch.int8:
            raise TypeError(f"Expected qweight dtype torch.int8, got {qweight.dtype}")
        if qweight.shape != (out_features, in_features):
            raise ValueError(
                f"Expected qweight shape {(out_features, in_features)}, got {tuple(qweight.shape)}"
            )

        self.in_features = in_features
        self.out_features = out_features
        self.granularity: Int8Granularity = granularity

        self.register_buffer("qweight", qweight.contiguous())
        self.register_buffer("scale", scale.to(torch.float32).contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone().contiguous())
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        granularity: Int8Granularity = "per_channel",
    ) -> QuantizedLinear:
        """Convert a standard `nn.Linear` module into a `QuantizedLinear` module."""
        quantizer = SymmetricInt8Quantizer(granularity=granularity, channel_dim=0)
        qtensor = quantizer.quantize(linear.weight.data)
        return cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            qweight=qtensor.qweight,
            scale=qtensor.scale,
            bias=linear.bias.data if linear.bias is not None else None,
            granularity=granularity,
        )

    def dequantize_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Dequantize stored INT8 weights back to floating point."""
        return (self.qweight.to(torch.float32) * self.scale).to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.dequantize_weight(dtype=x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, weight, bias)

    def storage_bytes(self) -> int:
        """Actual byte footprint of INT8 weight buffer, scales, and optional bias."""
        total = (
            self.qweight.numel() * self.qweight.element_size()
            + self.scale.numel() * self.scale.element_size()
        )
        if self.bias is not None:
            total += self.bias.numel() * self.bias.element_size()
        return total

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, granularity={self.granularity!r}"
        )


def pack_int4(qweight: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Pack signed 4-bit integers in `[-8, 7]` into `torch.uint8` (2 values per byte).

    The low nibble stores even indices and the high nibble stores odd indices along the last
    dimension. If the last dimension is odd, a single zero element is appended before packing.

    Args:
        qweight: Integer tensor with values in `[-8, 7]`.

    Returns:
        Tuple of `(packed_uint8_tensor, original_last_dim)`.
    """
    if qweight.ndim == 0:
        raise ValueError("pack_int4 requires a tensor with at least 1 dimension.")
    if qweight.min().item() < -8 or qweight.max().item() > 7:
        raise ValueError("Signed INT4 values must lie in [-8, 7].")

    orig_last_dim = qweight.shape[-1]
    shifted = (qweight.to(torch.int16) + _INT4_SIGN_OFFSET).to(torch.uint8)

    if orig_last_dim % 2 != 0:
        pad_shape = (*shifted.shape[:-1], 1)
        pad = torch.full(pad_shape, _INT4_SIGN_OFFSET, dtype=torch.uint8, device=shifted.device)
        shifted = torch.cat([shifted, pad], dim=-1)

    pairs = shifted.reshape(*shifted.shape[:-1], -1, 2)
    packed = (pairs[..., 0] & 0x0F) | ((pairs[..., 1] & 0x0F) << 4)
    return packed.contiguous(), orig_last_dim


def unpack_int4(packed: torch.Tensor, orig_last_dim: int) -> torch.Tensor:
    """Unpack `torch.uint8` nibble-packed bytes back to signed `torch.int8` in `[-8, 7]`."""
    if packed.dtype != torch.uint8:
        raise TypeError(f"Expected packed tensor dtype torch.uint8, got {packed.dtype}")

    low = (packed & 0x0F).to(torch.int8) - _INT4_SIGN_OFFSET
    high = ((packed >> 4) & 0x0F).to(torch.int8) - _INT4_SIGN_OFFSET
    unpacked = torch.stack([low, high], dim=-1).reshape(*packed.shape[:-1], -1)
    return unpacked[..., :orig_last_dim].contiguous()


@dataclass(frozen=True)
class QuantizedInt4Tensor:
    """Container for group-wise bit-packed INT4 weights and FP16 group scales."""

    qweight_packed: torch.Tensor
    scales: torch.Tensor
    group_size: int
    orig_shape: tuple[int, int]
    padded_in_features: int

    @property
    def nbytes(self) -> int:
        """Total byte footprint of packed INT4 bytes plus group scales."""
        return (
            self.qweight_packed.numel() * self.qweight_packed.element_size()
            + self.scales.numel() * self.scales.element_size()
        )


class GroupWiseInt4Quantizer:
    """GPTQ/AWQ-style group-wise symmetric INT4 weight quantizer with 2-per-byte bit-packing."""

    def __init__(self, group_size: int = 32) -> None:
        if group_size <= 0:
            raise ValueError(f"group_size must be positive, got {group_size}")
        self.group_size = group_size

    def quantize(self, weight: torch.Tensor) -> QuantizedInt4Tensor:
        """Quantize a 2D weight matrix `[out_features, in_features]` to bit-packed INT4."""
        if weight.ndim != 2:
            raise ValueError(
                "GroupWiseInt4Quantizer expects a 2D weight tensor, "
                f"got shape {tuple(weight.shape)}"
            )

        out_features, in_features = weight.shape
        w = weight.detach().to(torch.float32)

        remainder = in_features % self.group_size
        pad_cols = (self.group_size - remainder) if remainder != 0 else 0
        if pad_cols > 0:
            w = F.pad(w, (0, pad_cols), mode="constant", value=0.0)

        padded_in_features = w.shape[1]
        num_groups = padded_in_features // self.group_size
        grouped = w.reshape(out_features, num_groups, self.group_size)

        abs_max = grouped.abs().amax(dim=-1, keepdim=True)
        # Store group scales in FP16 (realistic GPTQ/AWQ overhead) with safe lower clamp.
        scales_fp32 = torch.clamp(abs_max / float(_INT4_QMAX), min=1e-5)
        scales_fp16 = scales_fp32.to(torch.float16)
        scales_for_quant = torch.clamp(scales_fp16.to(torch.float32), min=_SCALE_EPS)

        q_grouped = torch.clamp(
            torch.round(grouped / scales_for_quant),
            -_INT4_QMAX,
            _INT4_QMAX,
        ).to(torch.int8)
        q_flat = q_grouped.reshape(out_features, padded_in_features)
        qweight_packed, _ = pack_int4(q_flat)

        return QuantizedInt4Tensor(
            qweight_packed=qweight_packed,
            scales=scales_fp16.squeeze(-1).contiguous(),
            group_size=self.group_size,
            orig_shape=(out_features, in_features),
            padded_in_features=padded_in_features,
        )

    def dequantize(
        self,
        qtensor: QuantizedInt4Tensor,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Unpack 4-bit nibbles and dequantize group-wise weights back to floating point."""
        out_features, in_features = qtensor.orig_shape
        unpacked = unpack_int4(qtensor.qweight_packed, qtensor.padded_in_features)
        num_groups = qtensor.padded_in_features // qtensor.group_size
        grouped = unpacked.reshape(out_features, num_groups, qtensor.group_size).to(torch.float32)
        scales = qtensor.scales.to(torch.float32).unsqueeze(-1)
        recon = (grouped * scales).reshape(out_features, qtensor.padded_in_features)
        return recon[:, :in_features].to(dtype).contiguous()

    def quantize_dequantize(self, weight: torch.Tensor) -> torch.Tensor:
        """Convenience round-trip quantize followed by dequantize."""
        return self.dequantize(self.quantize(weight), dtype=weight.dtype)


class Int4QuantizedLinear(nn.Module):
    """Memory-compressed linear layer backed by nibble-packed INT4 weights and FP16 scales."""

    qweight_packed: torch.Tensor
    scales: torch.Tensor
    bias: torch.Tensor | None

    def __init__(
        self,
        in_features: int,
        out_features: int,
        qweight_packed: torch.Tensor,
        scales: torch.Tensor,
        group_size: int,
        padded_in_features: int,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if qweight_packed.dtype != torch.uint8:
            raise TypeError(
                f"Expected qweight_packed dtype torch.uint8, got {qweight_packed.dtype}"
            )

        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.padded_in_features = padded_in_features

        self.register_buffer("qweight_packed", qweight_packed.contiguous())
        self.register_buffer("scales", scales.contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone().contiguous())
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        group_size: int = 32,
    ) -> Int4QuantizedLinear:
        """Convert a standard `nn.Linear` module into an `Int4QuantizedLinear` module."""
        quantizer = GroupWiseInt4Quantizer(group_size=group_size)
        qtensor = quantizer.quantize(linear.weight.data)
        return cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            qweight_packed=qtensor.qweight_packed,
            scales=qtensor.scales,
            group_size=qtensor.group_size,
            padded_in_features=qtensor.padded_in_features,
            bias=linear.bias.data if linear.bias is not None else None,
        )

    def dequantize_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Unpack and dequantize stored INT4 weights back to floating point."""
        qtensor = QuantizedInt4Tensor(
            qweight_packed=self.qweight_packed,
            scales=self.scales,
            group_size=self.group_size,
            orig_shape=(self.out_features, self.in_features),
            padded_in_features=self.padded_in_features,
        )
        return GroupWiseInt4Quantizer(group_size=self.group_size).dequantize(qtensor, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.dequantize_weight(dtype=x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, weight, bias)

    def storage_bytes(self) -> int:
        """Actual byte footprint of packed INT4 weight buffer, scales, and optional bias."""
        total = (
            self.qweight_packed.numel() * self.qweight_packed.element_size()
            + self.scales.numel() * self.scales.element_size()
        )
        if self.bias is not None:
            total += self.bias.numel() * self.bias.element_size()
        return total

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, group_size={self.group_size}"
        )


def _should_skip_module(full_name: str, leaf_name: str, skip_patterns: Sequence[str]) -> bool:
    for pattern in skip_patterns:
        if (
            full_name == pattern
            or leaf_name == pattern
            or fnmatch.fnmatchcase(full_name, pattern)
            or fnmatch.fnmatchcase(leaf_name, pattern)
        ):
            return True
    return False


def quantize_model(
    model: nn.Module,
    method: QuantizationMethod = "int8_per_channel",
    group_size: int = 32,
    skip_modules: Sequence[str] | None = None,
    inplace: bool = False,
) -> nn.Module:
    """Replace `nn.Linear` layers in a PyTorch model with quantized linear modules.

    Args:
        model: Source FP32 PyTorch module.
        method: Quantization strategy (`"int8_per_channel"`, `"int8_per_tensor"`, `"int4_group"`).
        group_size: Group size for `"int4_group"` quantization.
        skip_modules: Optional sequence of module names, leaf names, or glob patterns to keep FP32.
        inplace: If False (default), operates on a deep copy so the original model stays untouched.

    Returns:
        Quantized PyTorch model in eval mode.
    """
    if method not in ("int8_per_tensor", "int8_per_channel", "int4_group"):
        raise ValueError(f"Unsupported quantization method: {method!r}")

    target_model = model if inplace else copy.deepcopy(model)
    skip_patterns = tuple(skip_modules or ())

    def _replace_recursive(parent: nn.Module, prefix: str = "") -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if _should_skip_module(full_name, child_name, skip_patterns):
                continue

            # Match exact nn.Linear (avoids NonDynamicallyQuantizableLinear inside
            # stock nn.MultiheadAttention which accesses .weight directly in C++).
            if type(child) is nn.Linear:
                if method == "int8_per_channel":
                    q_layer: nn.Module = QuantizedLinear.from_linear(
                        child, granularity="per_channel"
                    )
                elif method == "int8_per_tensor":
                    q_layer = QuantizedLinear.from_linear(child, granularity="per_tensor")
                else:
                    q_layer = Int4QuantizedLinear.from_linear(child, group_size=group_size)
                setattr(parent, child_name, q_layer)
            else:
                _replace_recursive(child, full_name)

    _replace_recursive(target_model)
    return target_model.eval()


def compute_model_weight_bytes(model: nn.Module) -> int:
    """Compute exact total memory (bytes) held by all model parameters and registered buffers."""
    seen_ptrs: set[int] = set()
    total_bytes = 0

    for tensor in list(model.parameters()) + list(model.buffers()):
        if tensor is None:
            continue
        data_ptr = tensor.data_ptr()
        if data_ptr in seen_ptrs:
            continue
        seen_ptrs.add(data_ptr)
        total_bytes += tensor.numel() * tensor.element_size()

    return total_bytes


def count_quantized_layers(model: nn.Module) -> int:
    """Count how many quantized linear modules are present in a model."""
    return sum(
        1 for m in model.modules() if isinstance(m, (QuantizedLinear, Int4QuantizedLinear))
    )


def summarize_quantization_error(
    fp32_model: nn.Module,
    quantized_model: nn.Module,
) -> dict[str, QuantizationErrorMetrics]:
    """Compute per-layer weight reconstruction metrics for every quantized linear layer."""
    fp32_modules = dict(fp32_model.named_modules())
    report: dict[str, QuantizationErrorMetrics] = {}

    for name, q_mod in quantized_model.named_modules():
        if isinstance(q_mod, (QuantizedLinear, Int4QuantizedLinear)):
            orig_mod = fp32_modules.get(name)
            if isinstance(orig_mod, nn.Linear):
                recon = q_mod.dequantize_weight(dtype=torch.float32)
                report[name] = compute_weight_error(orig_mod.weight.data, recon)

    return report

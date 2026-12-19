"""Unit and integration tests for INT8/INT4 quantizers, bit-packing, and model conversion."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from quant_bench.models import build_benchmark_model
from quant_bench.quantizers import (
    GroupWiseInt4Quantizer,
    Int4QuantizedLinear,
    QuantizedLinear,
    SymmetricInt8Quantizer,
    compute_model_weight_bytes,
    compute_weight_error,
    count_quantized_layers,
    pack_int4,
    quantize_model,
    summarize_quantization_error,
    unpack_int4,
)


def test_compute_weight_error_identical_tensors() -> None:
    w = torch.randn(32, 64)
    metrics = compute_weight_error(w, w.clone())
    assert metrics.mse == 0.0
    assert metrics.rmse == 0.0
    assert metrics.max_abs_error == 0.0
    assert metrics.cosine_similarity == pytest.approx(1.0, abs=1e-7)
    assert math.isinf(metrics.sqnr_db) and metrics.sqnr_db > 0


def test_compute_weight_error_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_weight_error(torch.randn(4, 4), torch.randn(4, 8))


def test_symmetric_int8_per_tensor_error_bounds_and_sqnr() -> None:
    torch.manual_seed(0)
    weight = torch.randn(128, 256)
    quantizer = SymmetricInt8Quantizer(granularity="per_tensor")
    qtensor = quantizer.quantize(weight)

    assert qtensor.qweight.dtype == torch.int8
    assert qtensor.scale.shape == (1,)
    assert qtensor.qweight.min().item() >= -127
    assert qtensor.qweight.max().item() <= 127

    recon = quantizer.dequantize(qtensor)
    metrics = compute_weight_error(weight, recon)
    assert metrics.sqnr_db > 35.0
    assert metrics.cosine_similarity > 0.9995
    assert metrics.max_abs_error <= float(qtensor.scale.item()) * 0.51


def test_symmetric_int8_per_channel_outperforms_per_tensor_with_outliers() -> None:
    torch.manual_seed(1)
    weight = torch.randn(64, 128) * 0.1
    # Inject a high-magnitude outlier channel to stress per-tensor dynamic range.
    weight[0] *= 50.0

    q_tensor = SymmetricInt8Quantizer(granularity="per_tensor")
    q_channel = SymmetricInt8Quantizer(granularity="per_channel")

    err_tensor = compute_weight_error(weight, q_tensor.quantize_dequantize(weight))
    err_channel = compute_weight_error(weight, q_channel.quantize_dequantize(weight))

    assert err_channel.sqnr_db > err_tensor.sqnr_db + 5.0
    assert err_channel.mse < err_tensor.mse
    assert err_channel.cosine_similarity > err_tensor.cosine_similarity


def test_quantized_linear_int8_storage_and_forward_accuracy() -> None:
    torch.manual_seed(2)
    linear = nn.Linear(128, 64, bias=True).eval()
    q_linear = QuantizedLinear.from_linear(linear, granularity="per_channel")

    fp32_bytes = linear.weight.numel() * 4 + linear.bias.numel() * 4
    assert q_linear.qweight.dtype == torch.int8
    assert q_linear.storage_bytes() < fp32_bytes / 3.5

    x = torch.randn(8, 128)
    with torch.no_grad():
        ref = linear(x)
        out = q_linear(x)

    assert out.shape == ref.shape
    err = compute_weight_error(ref, out)
    assert err.cosine_similarity > 0.9995
    assert err.sqnr_db > 35.0


def test_pack_unpack_int4_exact_roundtrip_all_signed_values() -> None:
    values = torch.arange(-8, 8, dtype=torch.int8).repeat(4, 3)  # shape (4, 48)
    packed, orig_dim = pack_int4(values)

    assert packed.dtype == torch.uint8
    assert packed.shape == (4, 24)
    assert orig_dim == 48

    unpacked = unpack_int4(packed, orig_dim)
    assert unpacked.dtype == torch.int8
    assert torch.equal(values, unpacked)


def test_pack_unpack_int4_odd_last_dimension_roundtrip() -> None:
    torch.manual_seed(3)
    values = torch.randint(-8, 8, (7, 19), dtype=torch.int8)
    packed, orig_dim = pack_int4(values)

    assert packed.dtype == torch.uint8
    assert packed.shape == (7, 10)
    assert orig_dim == 19

    unpacked = unpack_int4(packed, orig_dim)
    assert unpacked.shape == (7, 19)
    assert torch.equal(values, unpacked)


def test_pack_int4_out_of_range_raises() -> None:
    with pytest.raises(ValueError, match=r"\[-8, 7\]"):
        pack_int4(torch.tensor([[8, 0]], dtype=torch.int8))
    with pytest.raises(ValueError, match=r"\[-8, 7\]"):
        pack_int4(torch.tensor([[-9, 0]], dtype=torch.int8))


def test_groupwise_int4_quantizer_compression_and_sqnr() -> None:
    torch.manual_seed(4)
    weight = torch.randn(256, 512)
    quantizer = GroupWiseInt4Quantizer(group_size=32)
    qtensor = quantizer.quantize(weight)

    assert qtensor.qweight_packed.dtype == torch.uint8
    assert qtensor.qweight_packed.shape == (256, 256)
    assert qtensor.scales.dtype == torch.float16
    assert qtensor.scales.shape == (256, 16)

    fp32_bytes = weight.numel() * 4
    compression_ratio = fp32_bytes / qtensor.nbytes
    # 32 weights: 128 FP32 bytes -> 16 packed bytes + 2 FP16 scale bytes = 18 bytes (~7.11x)
    assert 6.5 < compression_ratio < 7.5

    recon = quantizer.dequantize(qtensor)
    assert recon.shape == weight.shape
    metrics = compute_weight_error(weight, recon)
    assert metrics.sqnr_db > 18.0
    assert metrics.cosine_similarity > 0.99


def test_groupwise_int4_handles_non_divisible_in_features() -> None:
    torch.manual_seed(5)
    weight = torch.randn(37, 75)
    quantizer = GroupWiseInt4Quantizer(group_size=32)
    qtensor = quantizer.quantize(weight)

    assert qtensor.padded_in_features == 96
    recon = quantizer.dequantize(qtensor)
    assert recon.shape == (37, 75)
    metrics = compute_weight_error(weight, recon)
    assert metrics.cosine_similarity > 0.99


def test_int4_quantized_linear_forward_and_storage() -> None:
    torch.manual_seed(6)
    linear = nn.Linear(256, 128, bias=True).eval()
    q4_linear = Int4QuantizedLinear.from_linear(linear, group_size=32)

    fp32_bytes = linear.weight.numel() * 4 + linear.bias.numel() * 4
    assert q4_linear.storage_bytes() < fp32_bytes / 6.0

    x = torch.randn(10, 256)
    with torch.no_grad():
        ref = linear(x)
        out = q4_linear(x)

    assert out.shape == ref.shape
    err = compute_weight_error(ref, out)
    assert err.cosine_similarity > 0.99


@pytest.mark.parametrize("method", ["int8_per_tensor", "int8_per_channel", "int4_group"])
def test_quantize_model_mlp_preserves_shapes_and_accuracy(method: str) -> None:
    model, sample_input = build_benchmark_model("mlp", batch_size=32, seed=42)
    orig_first_weight = model.backbone[0].weight.detach().clone()

    q_model = quantize_model(model, method=method, group_size=32)

    # Original FP32 model must remain untouched when inplace=False.
    assert isinstance(model.backbone[0], nn.Linear)
    assert torch.equal(model.backbone[0].weight, orig_first_weight)
    assert count_quantized_layers(q_model) == 5

    with torch.no_grad():
        ref_out = model(sample_input)
        q_out = q_model(sample_input)

    assert q_out.shape == ref_out.shape
    fp32_bytes = compute_model_weight_bytes(model)
    q_bytes = compute_model_weight_bytes(q_model)
    expected_min_ratio = 5.5 if method == "int4_group" else 3.5
    assert fp32_bytes / q_bytes > expected_min_ratio

    err = compute_weight_error(ref_out, q_out)
    assert err.cosine_similarity > (0.98 if method == "int4_group" else 0.999)

    top1_agree = float((ref_out.argmax(dim=-1) == q_out.argmax(dim=-1)).float().mean().item())
    assert top1_agree >= (0.85 if method == "int4_group" else 0.95)


@pytest.mark.parametrize("method", ["int8_per_channel", "int4_group"])
def test_quantize_model_transformer_end_to_end(method: str) -> None:
    model, sample_input = build_benchmark_model("transformer", batch_size=16, seq_len=16, seed=7)
    q_model = quantize_model(model, method=method, group_size=32)

    # input_proj + 3 blocks * (q, k, v, out, fc1, fc2) + classifier = 20 Linear layers.
    assert count_quantized_layers(q_model) == 20

    with torch.no_grad():
        ref_out = model(sample_input)
        q_out = q_model(sample_input)

    assert q_out.shape == ref_out.shape
    err = compute_weight_error(ref_out, q_out)
    assert err.cosine_similarity > (0.98 if method == "int4_group" else 0.999)

    layer_report = summarize_quantization_error(model, q_model)
    assert len(layer_report) == 20
    assert all(m.cosine_similarity > 0.98 for m in layer_report.values())


def test_quantize_model_skip_modules_exact_and_pattern() -> None:
    model, _ = build_benchmark_model("transformer", batch_size=4, seq_len=8, seed=11)
    q_model = quantize_model(
        model,
        method="int8_per_channel",
        skip_modules=["classifier", "blocks.0.*"],
    )

    assert isinstance(q_model.classifier, nn.Linear)
    assert isinstance(q_model.blocks[0].fc1, nn.Linear)
    assert isinstance(q_model.blocks[0].attn.q_proj, nn.Linear)
    assert isinstance(q_model.blocks[1].fc1, QuantizedLinear)
    assert isinstance(q_model.input_proj, QuantizedLinear)
    # 20 total - 1 (classifier) - 6 (blocks.0.*) = 13 quantized layers.
    assert count_quantized_layers(q_model) == 13

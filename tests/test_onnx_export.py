"""Integration tests for PyTorch -> ONNX export and ONNX Runtime numerical parity."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quant_bench.models import build_benchmark_model
from quant_bench.onnx_export import (
    create_ort_session,
    export_to_onnx,
    is_onnx_available,
    is_onnxruntime_available,
    run_onnx_inference,
    verify_onnx_parity,
)

pytestmark = pytest.mark.skipif(
    not (is_onnx_available() and is_onnxruntime_available()),
    reason="Optional onnx and onnxruntime packages are not installed.",
)


@pytest.mark.parametrize("arch", ["mlp", "transformer"])
def test_export_to_onnx_and_verify_parity(arch: str, tmp_path: Path) -> None:
    model, sample_input = build_benchmark_model(arch=arch, batch_size=8, seq_len=16, seed=42)
    onnx_path = export_to_onnx(
        model,
        sample_input,
        tmp_path / f"{arch}.onnx",
        opset_version=18,
        dynamic_batch=True,
    )
    assert onnx_path.exists()
    assert onnx_path.stat().st_size > 0

    report = verify_onnx_parity(model, onnx_path, sample_input, atol=1e-4, rtol=1e-3)
    assert report.passed is True
    assert report.max_abs_diff < 1e-4
    assert report.cosine_similarity > 0.99999
    assert report.top1_agreement_pct == 100.0


def test_onnx_dynamic_batch_size_inference(tmp_path: Path) -> None:
    model, sample_input = build_benchmark_model("transformer", batch_size=4, seq_len=16, seed=99)
    onnx_path = export_to_onnx(
        model,
        sample_input,
        tmp_path / "dynamic_transformer.onnx",
        dynamic_batch=True,
    )
    session = create_ort_session(onnx_path)

    # Run with a different batch size than used during export.
    larger_input = torch.randn(12, 16, 256)
    with torch.no_grad():
        torch_out = model(larger_input).numpy()
    ort_out = run_onnx_inference(session, larger_input)

    assert ort_out.shape == torch_out.shape == (12, 16)
    assert float(abs(torch_out - ort_out).max()) < 1e-4


def test_verify_onnx_parity_missing_file_raises(tmp_path: Path) -> None:
    model, sample_input = build_benchmark_model("mlp", batch_size=4, seed=1)
    with pytest.raises(FileNotFoundError):
        verify_onnx_parity(model, tmp_path / "does_not_exist.onnx", sample_input)

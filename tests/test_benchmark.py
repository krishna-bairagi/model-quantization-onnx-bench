"""Tests for latency measurement, output drift, benchmark runner, formatters, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from quant_bench.benchmark import (
    compute_output_drift,
    format_json_report,
    format_markdown_table,
    measure_latency,
    run_benchmark_suite,
)
from quant_bench.cli import main as cli_main
from quant_bench.models import build_benchmark_model
from quant_bench.onnx_export import is_onnx_available, is_onnxruntime_available


def test_compute_output_drift_metrics() -> None:
    torch.manual_seed(10)
    ref = torch.randn(16, 10)
    noisy = ref + 1e-3 * torch.randn_like(ref)

    drift = compute_output_drift(ref, noisy)
    assert drift.max_abs_diff > 0.0
    assert drift.mse < 1e-4
    assert drift.cosine_similarity > 0.9999
    assert drift.top1_agreement_pct >= 93.75


def test_measure_latency_percentiles_ordered() -> None:
    x = torch.randn(8, 64)
    w = torch.randn(64, 64)
    metrics = measure_latency(lambda: x @ w, batch_size=8, warmup_runs=2, timed_runs=15)

    assert metrics.p50_ms > 0.0
    assert metrics.p50_ms <= metrics.p90_ms <= metrics.p99_ms
    assert metrics.throughput_samples_per_sec > 0.0
    assert metrics.warmup_runs == 2
    assert metrics.timed_runs == 15


def test_run_benchmark_suite_and_formatters(tmp_path: Path) -> None:
    model, sample_input = build_benchmark_model("mlp", batch_size=8, seed=42)
    report = run_benchmark_suite(
        model=model,
        sample_input=sample_input,
        model_name="test_mlp",
        group_size=32,
        warmup_runs=2,
        timed_runs=6,
        include_onnx=True,
        onnx_dir=tmp_path,
    )

    methods = [r.method for r in report.results]
    assert methods[:4] == ["fp32", "int8_per_tensor", "int8_per_channel", "int4_group"]
    if is_onnx_available() and is_onnxruntime_available():
        assert report.onnx_included is True
        assert "onnxruntime_fp32" in methods
        assert (tmp_path / "test_mlp.onnx").exists()

    fp32_res = report.results[0]
    int8_ch_res = report.results[2]
    int4_res = report.results[3]
    assert fp32_res.compression_ratio == pytest.approx(1.0)
    assert int8_ch_res.compression_ratio > 3.5
    assert int4_res.compression_ratio > 5.5
    assert int4_res.compression_ratio > int8_ch_res.compression_ratio
    assert int8_ch_res.avg_weight_sqnr_db is not None and int8_ch_res.avg_weight_sqnr_db > 35.0
    assert int4_res.avg_weight_sqnr_db is not None and int4_res.avg_weight_sqnr_db > 18.0

    md = format_markdown_table(report)
    assert "| Variant |" in md
    assert "FP32 Baseline" in md
    assert "INT4 (Group-Wise g=32)" in md

    parsed = json.loads(format_json_report(report))
    assert parsed["model_name"] == "test_mlp"
    assert len(parsed["results"]) == len(report.results)


def test_cli_run_writes_json_and_markdown(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    json_out = tmp_path / "report.json"
    md_out = tmp_path / "report.md"

    exit_code = cli_main(
        [
            "run",
            "--model",
            "mlp",
            "--batch-size",
            "8",
            "--warmup",
            "1",
            "--runs",
            "4",
            "--no-onnx",
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ]
    )
    assert exit_code == 0

    stdout = capsys.readouterr().out
    assert "Benchmark Report: `benchmark_mlp`" in stdout
    assert json_out.exists()
    assert md_out.exists()

    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["batch_size"] == 8
    assert payload["onnx_included"] is False
    assert len(payload["results"]) == 4

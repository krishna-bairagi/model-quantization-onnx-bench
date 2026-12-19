"""Inference latency, weight compression, and output drift benchmarking suite."""

from __future__ import annotations

import math
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict

from quant_bench.onnx_export import (
    create_ort_session,
    export_to_onnx,
    is_onnx_available,
    is_onnxruntime_available,
    run_onnx_inference,
)
from quant_bench.quantizers import (
    QuantizationMethod,
    compute_model_weight_bytes,
    count_quantized_layers,
    quantize_model,
    summarize_quantization_error,
)


class OutputDriftMetrics(BaseModel):
    """Numerical drift of a candidate backend/quantized model relative to FP32."""

    model_config = ConfigDict(frozen=True)

    max_abs_diff: float
    mse: float
    cosine_similarity: float
    top1_agreement_pct: float


class LatencyMetrics(BaseModel):
    """Latency percentiles (ms) and throughput (samples/sec) from timed inference runs."""

    model_config = ConfigDict(frozen=True)

    p50_ms: float
    p90_ms: float
    p99_ms: float
    mean_ms: float
    throughput_samples_per_sec: float
    warmup_runs: int
    timed_runs: int


class VariantBenchmarkResult(BaseModel):
    """Benchmark metrics for a single precision or runtime variant."""

    model_config = ConfigDict(frozen=True)

    name: str
    method: str
    memory_kb: float
    memory_mb: float
    compression_ratio: float
    quantized_layers: int
    avg_weight_sqnr_db: float | None
    drift: OutputDriftMetrics
    latency: LatencyMetrics


class BenchmarkSuiteReport(BaseModel):
    """Complete benchmark report across FP32, INT8, INT4, and optional ONNX Runtime."""

    model_config = ConfigDict(frozen=True)

    model_name: str
    batch_size: int
    input_shape: list[int]
    device: str
    group_size: int
    onnx_included: bool
    results: list[VariantBenchmarkResult]


def compute_output_drift(
    fp32_output: torch.Tensor | np.ndarray,
    candidate_output: torch.Tensor | np.ndarray,
) -> OutputDriftMetrics:
    """Measure numerical drift and top-1 classification agreement vs FP32 baseline."""
    ref = (
        fp32_output.detach().cpu().numpy()
        if isinstance(fp32_output, torch.Tensor)
        else np.asarray(fp32_output)
    ).astype(np.float64)
    cand = (
        candidate_output.detach().cpu().numpy()
        if isinstance(candidate_output, torch.Tensor)
        else np.asarray(candidate_output)
    ).astype(np.float64)

    if ref.shape != cand.shape:
        raise ValueError(f"Output shape mismatch: ref={ref.shape} vs cand={cand.shape}")

    diff = ref - cand
    max_abs_diff = float(np.max(np.abs(diff))) if diff.size > 0 else 0.0
    mse = float(np.mean(diff * diff)) if diff.size > 0 else 0.0

    ref_flat = ref.reshape(-1)
    cand_flat = cand.reshape(-1)
    ref_norm = float(np.linalg.norm(ref_flat))
    cand_norm = float(np.linalg.norm(cand_flat))
    if ref_norm == 0.0 and cand_norm == 0.0:
        cosine_sim = 1.0
    elif ref_norm == 0.0 or cand_norm == 0.0:
        cosine_sim = 0.0
    else:
        cosine_sim = float(np.dot(ref_flat, cand_flat) / (ref_norm * cand_norm))
        cosine_sim = max(-1.0, min(1.0, cosine_sim))

    if ref.ndim >= 2 and ref.shape[-1] > 1:
        ref_top1 = np.argmax(ref, axis=-1)
        cand_top1 = np.argmax(cand, axis=-1)
        top1_agreement_pct = float(np.mean(ref_top1 == cand_top1) * 100.0)
    else:
        top1_agreement_pct = 100.0

    return OutputDriftMetrics(
        max_abs_diff=max_abs_diff,
        mse=mse,
        cosine_similarity=cosine_sim,
        top1_agreement_pct=top1_agreement_pct,
    )


def measure_latency(
    fn: Callable[[], Any],
    batch_size: int,
    warmup_runs: int = 5,
    timed_runs: int = 30,
) -> LatencyMetrics:
    """Measure P50/P90/P99 latency (ms) and throughput (samples/sec) with warmup."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if warmup_runs < 0:
        raise ValueError(f"warmup_runs must be >= 0, got {warmup_runs}")
    if timed_runs <= 0:
        raise ValueError(f"timed_runs must be positive, got {timed_runs}")

    for _ in range(warmup_runs):
        fn()

    latencies_ms: list[float] = []
    for _ in range(timed_runs):
        start = time.perf_counter()
        fn()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        latencies_ms.append(elapsed_ms)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    p50_ms = float(np.percentile(arr, 50))
    p90_ms = float(np.percentile(arr, 90))
    p99_ms = float(np.percentile(arr, 99))
    mean_ms = float(np.mean(arr))
    throughput = float(batch_size / (mean_ms / 1000.0)) if mean_ms > 0.0 else 0.0

    return LatencyMetrics(
        p50_ms=p50_ms,
        p90_ms=p90_ms,
        p99_ms=p99_ms,
        mean_ms=mean_ms,
        throughput_samples_per_sec=throughput,
        warmup_runs=warmup_runs,
        timed_runs=timed_runs,
    )


def _mean_finite_sqnr(sqnr_values: list[float]) -> float | None:
    finite = [v for v in sqnr_values if math.isfinite(v)]
    if not finite:
        return None
    return float(sum(finite) / len(finite))


def run_benchmark_suite(
    model: nn.Module,
    sample_input: torch.Tensor,
    model_name: str = "model",
    group_size: int = 32,
    skip_modules: Sequence[str] | None = None,
    warmup_runs: int = 5,
    timed_runs: int = 30,
    include_onnx: bool = True,
    onnx_dir: str | Path | None = None,
) -> BenchmarkSuiteReport:
    """Run FP32 vs INT8 vs INT4 vs optional ONNX Runtime compression and latency benchmarks."""
    fp32_model = model.eval()
    x = sample_input.detach()
    batch_size = int(x.shape[0])
    device = str(x.device)

    with torch.no_grad():
        fp32_out = fp32_model(x)

    fp32_bytes = compute_model_weight_bytes(fp32_model)
    fp32_kb = fp32_bytes / 1024.0
    fp32_mb = fp32_kb / 1024.0

    def _run_torch(m: nn.Module) -> Callable[[], torch.Tensor]:
        def _step() -> torch.Tensor:
            with torch.no_grad():
                return m(x)

        return _step

    results: list[VariantBenchmarkResult] = [
        VariantBenchmarkResult(
            name="FP32 Baseline",
            method="fp32",
            memory_kb=fp32_kb,
            memory_mb=fp32_mb,
            compression_ratio=1.0,
            quantized_layers=0,
            avg_weight_sqnr_db=None,
            drift=compute_output_drift(fp32_out, fp32_out),
            latency=measure_latency(
                _run_torch(fp32_model),
                batch_size=batch_size,
                warmup_runs=warmup_runs,
                timed_runs=timed_runs,
            ),
        )
    ]

    variants: list[tuple[str, QuantizationMethod]] = [
        ("INT8 (Per-Tensor)", "int8_per_tensor"),
        ("INT8 (Per-Channel)", "int8_per_channel"),
        (f"INT4 (Group-Wise g={group_size})", "int4_group"),
    ]

    for label, method in variants:
        q_model = quantize_model(
            fp32_model,
            method=method,
            group_size=group_size,
            skip_modules=skip_modules,
            inplace=False,
        )
        with torch.no_grad():
            q_out = q_model(x)

        q_bytes = compute_model_weight_bytes(q_model)
        q_kb = q_bytes / 1024.0
        q_mb = q_kb / 1024.0
        compression = (fp32_bytes / q_bytes) if q_bytes > 0 else 1.0

        layer_errors = summarize_quantization_error(fp32_model, q_model)
        avg_sqnr = _mean_finite_sqnr([m.sqnr_db for m in layer_errors.values()])

        results.append(
            VariantBenchmarkResult(
                name=label,
                method=method,
                memory_kb=q_kb,
                memory_mb=q_mb,
                compression_ratio=compression,
                quantized_layers=count_quantized_layers(q_model),
                avg_weight_sqnr_db=avg_sqnr,
                drift=compute_output_drift(fp32_out, q_out),
                latency=measure_latency(
                    _run_torch(q_model),
                    batch_size=batch_size,
                    warmup_runs=warmup_runs,
                    timed_runs=timed_runs,
                ),
            )
        )

    onnx_included = False
    if include_onnx and is_onnx_available() and is_onnxruntime_available():
        onnx_included = True
        if onnx_dir is not None:
            target_dir = Path(onnx_dir)
            target_dir.mkdir(parents=True, exist_ok=True)
            onnx_file = export_to_onnx(fp32_model, x, target_dir / f"{model_name}.onnx")
            ort_result = _benchmark_onnx_variant(
                onnx_file=onnx_file,
                x=x,
                fp32_out=fp32_out,
                fp32_bytes=fp32_bytes,
                batch_size=batch_size,
                warmup_runs=warmup_runs,
                timed_runs=timed_runs,
            )
            results.append(ort_result)
        else:
            with tempfile.TemporaryDirectory(prefix="quant_bench_onnx_") as tmp_dir:
                onnx_file = export_to_onnx(fp32_model, x, Path(tmp_dir) / f"{model_name}.onnx")
                ort_result = _benchmark_onnx_variant(
                    onnx_file=onnx_file,
                    x=x,
                    fp32_out=fp32_out,
                    fp32_bytes=fp32_bytes,
                    batch_size=batch_size,
                    warmup_runs=warmup_runs,
                    timed_runs=timed_runs,
                )
                results.append(ort_result)

    return BenchmarkSuiteReport(
        model_name=model_name,
        batch_size=batch_size,
        input_shape=list(x.shape),
        device=device,
        group_size=group_size,
        onnx_included=onnx_included,
        results=results,
    )


def _benchmark_onnx_variant(
    onnx_file: Path,
    x: torch.Tensor,
    fp32_out: torch.Tensor,
    fp32_bytes: int,
    batch_size: int,
    warmup_runs: int,
    timed_runs: int,
) -> VariantBenchmarkResult:
    session = create_ort_session(onnx_file)
    x_np = x.detach().cpu().numpy()
    ort_out = run_onnx_inference(session, x_np)

    file_bytes = onnx_file.stat().st_size
    mem_kb = file_bytes / 1024.0
    mem_mb = mem_kb / 1024.0
    compression = (fp32_bytes / file_bytes) if file_bytes > 0 else 1.0

    return VariantBenchmarkResult(
        name="ONNX Runtime (FP32)",
        method="onnxruntime_fp32",
        memory_kb=mem_kb,
        memory_mb=mem_mb,
        compression_ratio=compression,
        quantized_layers=0,
        avg_weight_sqnr_db=None,
        drift=compute_output_drift(fp32_out, ort_out),
        latency=measure_latency(
            lambda: run_onnx_inference(session, x_np),
            batch_size=batch_size,
            warmup_runs=warmup_runs,
            timed_runs=timed_runs,
        ),
    )


def format_markdown_table(report: BenchmarkSuiteReport) -> str:
    """Format a BenchmarkSuiteReport as a GitHub-flavored Markdown comparison table."""
    lines = [
        f"### Benchmark Report: `{report.model_name}` "
        f"(input={tuple(report.input_shape)}, device={report.device})",
        "",
        "| Variant | Memory (MB) | Compression | Avg SQNR (dB) | Cos Sim | Top-1 Agree | "
        "Max Abs Diff | P50 (ms) | P90 (ms) | P99 (ms) | Throughput (samp/s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in report.results:
        sqnr_str = f"{row.avg_weight_sqnr_db:.2f}" if row.avg_weight_sqnr_db is not None else "—"
        lines.append(
            f"| {row.name} | {row.memory_mb:.2f} | {row.compression_ratio:.2f}x | "
            f"{sqnr_str} | {row.drift.cosine_similarity:.6f} | "
            f"{row.drift.top1_agreement_pct:.1f}% | {row.drift.max_abs_diff:.2e} | "
            f"{row.latency.p50_ms:.2f} | {row.latency.p90_ms:.2f} | {row.latency.p99_ms:.2f} | "
            f"{row.latency.throughput_samples_per_sec:.1f} |"
        )

    return "\n".join(lines)


def format_json_report(report: BenchmarkSuiteReport, indent: int = 2) -> str:
    """Serialize a BenchmarkSuiteReport to formatted JSON."""
    return report.model_dump_json(indent=indent)

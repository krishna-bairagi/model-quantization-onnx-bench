"""End-to-end Transformer quantization, weight SQNR diagnostics, and ONNX Runtime benchmark."""

from __future__ import annotations

import tempfile
from pathlib import Path

from quant_bench import (
    build_benchmark_model,
    export_to_onnx,
    format_markdown_table,
    is_onnx_available,
    is_onnxruntime_available,
    quantize_model,
    run_benchmark_suite,
    summarize_quantization_error,
    verify_onnx_parity,
)


def main() -> None:
    model, sample_input = build_benchmark_model(
        arch="transformer",
        batch_size=16,
        seq_len=32,
        seed=42,
    )

    print("Running FP32 vs INT8 vs INT4 vs ONNX Runtime benchmark suite...")
    report = run_benchmark_suite(
        model=model,
        sample_input=sample_input,
        model_name="benchmark_transformer",
        group_size=32,
        warmup_runs=5,
        timed_runs=30,
        include_onnx=True,
    )
    print()
    print(format_markdown_table(report))

    print("\nLayer-wise Weight Quantization SQNR (dB) Sample (INT8 Per-Channel vs INT4 g=32):")
    q_int8 = quantize_model(model, method="int8_per_channel")
    q_int4 = quantize_model(model, method="int4_group", group_size=32)
    err_int8 = summarize_quantization_error(model, q_int8)
    err_int4 = summarize_quantization_error(model, q_int4)

    print("| Layer | INT8 Per-Ch SQNR (dB) | INT8 Cos Sim | INT4 (g=32) SQNR (dB) | INT4 Cos Sim |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for layer_name in list(err_int8.keys())[:8]:
        m8 = err_int8[layer_name]
        m4 = err_int4[layer_name]
        print(
            f"| `{layer_name}` | {m8.sqnr_db:.2f} | {m8.cosine_similarity:.6f} | "
            f"{m4.sqnr_db:.2f} | {m4.cosine_similarity:.6f} |"
        )

    if is_onnx_available() and is_onnxruntime_available():
        with tempfile.TemporaryDirectory(prefix="quant_bench_example_") as tmp_dir:
            onnx_path = export_to_onnx(
                model,
                sample_input,
                Path(tmp_dir) / "benchmark_transformer.onnx",
            )
            parity = verify_onnx_parity(model, onnx_path, sample_input)
            print(
                f"\nONNX Parity Check: passed={parity.passed}, "
                f"max_abs_diff={parity.max_abs_diff:.2e}, "
                f"cosine_similarity={parity.cosine_similarity:.6f}, "
                f"top1_agreement={parity.top1_agreement_pct:.1f}%"
            )


if __name__ == "__main__":
    main()

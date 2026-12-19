"""Command-line interface for model quantization and ONNX benchmarking."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from quant_bench.benchmark import format_json_report, format_markdown_table, run_benchmark_suite
from quant_bench.models import build_benchmark_model


def build_parser() -> argparse.ArgumentParser:
    """Build the `quant-bench` argument parser."""
    parser = argparse.ArgumentParser(
        prog="quant-bench",
        description="PyTorch INT8/INT4 weight quantization & ONNX Runtime benchmarking CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="Run quantization & inference benchmarks on a built-in PyTorch model.",
    )
    run_parser.add_argument(
        "--model",
        choices=("transformer", "mlp"),
        default="transformer",
        help="Built-in architecture to benchmark (default: transformer).",
    )
    run_parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Inference batch size (default: 16).",
    )
    run_parser.add_argument(
        "--seq-len",
        type=int,
        default=32,
        help="Sequence length for transformer model (default: 32).",
    )
    run_parser.add_argument(
        "--group-size",
        type=int,
        default=32,
        help="Group size for INT4 group-wise quantization (default: 32).",
    )
    run_parser.add_argument(
        "--skip-modules",
        nargs="*",
        default=None,
        help="Optional module names/patterns to keep in FP32 (e.g. classifier).",
    )
    run_parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Warmup iterations per backend (default: 5).",
    )
    run_parser.add_argument(
        "--runs",
        type=int,
        default=30,
        help="Timed iterations per backend (default: 30).",
    )
    run_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic weights and inputs (default: 42).",
    )
    run_parser.add_argument(
        "--no-onnx",
        action="store_true",
        help="Skip ONNX export and ONNX Runtime benchmarking.",
    )
    run_parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional file path to save the full JSON benchmark report.",
    )
    run_parser.add_argument(
        "--md-out",
        type=Path,
        default=None,
        help="Optional file path to save the Markdown benchmark table.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `quant-bench`."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        model, sample_input = build_benchmark_model(
            arch=args.model,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            seed=args.seed,
        )
        report = run_benchmark_suite(
            model=model,
            sample_input=sample_input,
            model_name=f"benchmark_{args.model}",
            group_size=args.group_size,
            skip_modules=args.skip_modules,
            warmup_runs=args.warmup,
            timed_runs=args.runs,
            include_onnx=not args.no_onnx,
        )
        markdown = format_markdown_table(report)
        print(markdown)

        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(format_json_report(report), encoding="utf-8")
        if args.md_out is not None:
            args.md_out.parent.mkdir(parents=True, exist_ok=True)
            args.md_out.write_text(markdown + "\n", encoding="utf-8")
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

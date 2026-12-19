# model-quantization-onnx-bench

**PyTorch INT8/INT4 weight quantization (per-channel & group-wise bit-packing), SQNR/drift diagnostics, ONNX Runtime parity, and latency benchmarking toolkit.**

A lightweight, production-grade Python package for compressing PyTorch `nn.Linear`-based models (MLPs, Transformers, and custom modules) to real low-bit storage formats, measuring layer-wise Signal-to-Quantization-Noise Ratio (SQNR) and output drift, verifying PyTorch → ONNX Runtime numerical parity, and generating reproducible Markdown and JSON benchmark reports.

## Key Capabilities

- **Symmetric INT8 Weight Quantization (`SymmetricInt8Quantizer`, `QuantizedLinear`)**
  - Supports both `per_tensor` and `per_channel` (output-channel) symmetric quantization (`[-127, 127]`) stored in `torch.int8` buffers (~3.9x model memory reduction).
- **GPTQ/AWQ-Style Group-Wise INT4 Quantization with Real Bit-Packing (`GroupWiseInt4Quantizer`, `Int4QuantizedLinear`)**
  - Configurable `group_size` (e.g., `32`, `64`, `128`) with FP16 group scales and lossless 2-values-per-byte nibble packing (`pack_int4` / `unpack_int4`) into `torch.uint8` (~6.9x–7.7x model memory reduction).
- **Drop-In Model Compression (`quantize_model`)**
  - Non-destructively clones any PyTorch `nn.Module`, replaces `nn.Linear` layers with `QuantizedLinear` or `Int4QuantizedLinear`, and supports `skip_modules` (exact names or glob patterns like `classifier`, `blocks.0.*`).
- **Quantization Quality Diagnostics (`compute_weight_error`, `summarize_quantization_error`)**
  - Computes per-layer MSE, RMSE, max absolute error, cosine similarity, and SQNR (dB).
- **PyTorch → ONNX Export & Parity Verification (`export_to_onnx`, `verify_onnx_parity`)**
  - Exports dynamic-batch ONNX graphs (opset 18 with `torch.export` / `dynamo=True`, with clean fallback on older PyTorch versions), validates with `onnx.checker`, and verifies ONNX Runtime numerical parity. Works gracefully when optional `onnx`/`onnxruntime` extras are not installed.
- **Latency & Drift Benchmark Suite (`run_benchmark_suite`, `quant-bench` CLI)**
  - Measures actual parameter/buffer footprint (KB/MB), compression ratio, output drift vs. FP32 (max abs diff, MSE, cosine similarity, top-1 classification agreement), warmup-stabilized P50/P90/P99 latency (ms), and throughput (samples/sec).

## Quantization & Benchmarking Pipeline

```mermaid
flowchart LR
    A["FP32 PyTorch Model"] --> B{"Optimization Path"}
    B -->|"int8_per_tensor / int8_per_channel"| C["SymmetricInt8Quantizer<br/>(int8 weights + FP32 scales)"]
    B -->|"int4_group (g=32)"| D["GroupWiseInt4Quantizer<br/>(uint8 2x4-bit packed + FP16 scales)"]
    B -->|"ONNX Export (opset 18)"| E["ONNX Graph +<br/>ONNX Runtime Session"]
    C --> F["Weight Error & SQNR (dB)<br/>+ Memory Footprint"]
    D --> F
    E --> G["ONNX Parity Check<br/>(allclose / cosine / top-1)"]
    F --> H["Benchmark Suite<br/>(Drift, P50/P90/P99, Throughput)"]
    G --> H
    H --> I["Markdown Table & JSON Report"]
```

## Real Benchmark Results

Measured via `python examples/benchmark_transformer.py` on Apple Silicon CPU (`BenchmarkTransformer`, 3 encoder blocks, `embed_dim=256`, `ffn_dim=1024`, 20 `nn.Linear` layers, input `(16, 32, 256)`, 5 warmup runs, 30 timed runs):

| Variant | Memory (MB) | Compression | Avg SQNR (dB) | Cos Sim | Top-1 Agree | Max Abs Diff | P50 (ms) | P90 (ms) | P99 (ms) | Throughput (samp/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 Baseline | 9.31 | 1.00x | — | 1.000000 | 100.0% | 0.00e+00 | 6.11 | 6.69 | 7.09 | 2594.9 |
| INT8 (Per-Tensor) | 2.36 | 3.95x | 48.09 | 0.999987 | 100.0% | 3.68e-03 | 8.35 | 9.97 | 11.36 | 1852.0 |
| INT8 (Per-Channel) | 2.38 | 3.90x | 48.13 | 0.999986 | 100.0% | 3.52e-03 | 7.92 | 8.79 | 10.11 | 1973.3 |
| INT4 (Group-Wise g=32) | 1.34 | 6.92x | 23.32 | 0.996024 | 93.8% | 7.16e-02 | 11.29 | 11.95 | 13.06 | 1403.2 |
| ONNX Runtime (FP32) | 9.44 | 0.99x | — | 1.000000 | 100.0% | 3.58e-07 | 10.19 | 11.03 | 22.18 | 1473.5 |

> **Note on Latency:** `QuantizedLinear` and `Int4QuantizedLinear` perform pure-PyTorch on-the-fly weight dequantization into `F.linear` to remain portable across CPU/MPS/CUDA without custom C++/CUDA kernels. In memory-bound LLM/serving deployments, the 3.9x–6.9x weight memory reduction directly reduces VRAM and DRAM bandwidth pressure when paired with fused INT8/INT4 GEMM kernels.

## Quickstart

### Installation

```bash
git clone https://github.com/krishna-bairagi/model-quantization-onnx-bench.git
cd model-quantization-onnx-bench

uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[onnx,dev]"
```

If you only need PyTorch INT8/INT4 quantization without ONNX Runtime:

```bash
uv pip install -e .
```

### CLI Usage

```bash
# Run full benchmark suite on the built-in Transformer model
quant-bench run --model transformer --batch-size 16 --group-size 32

# Run on the built-in MLP and save Markdown + JSON reports
quant-bench run --model mlp --batch-size 16 --json-out artifacts/mlp.json --md-out artifacts/mlp.md

# Skip ONNX Runtime or keep specific sensitive layers in FP32
quant-bench run --model transformer --batch-size 16 --skip-modules classifier --no-onnx
```

### Run the Transformer Example

```bash
python examples/benchmark_transformer.py
```

## Python API

### 1. Compress Any PyTorch Model (INT8 or Bit-Packed INT4)

```python
import torch
from quant_bench import (
    build_benchmark_model,
    compute_model_weight_bytes,
    quantize_model,
    summarize_quantization_error,
)

model, sample_input = build_benchmark_model("transformer", batch_size=16)

# Per-channel symmetric INT8 (~3.9x smaller)
q_int8 = quantize_model(model, method="int8_per_channel", skip_modules=["classifier"])

# Group-wise bit-packed INT4 (~6.9x smaller)
q_int4 = quantize_model(model, method="int4_group", group_size=32)

fp32_mb = compute_model_weight_bytes(model) / (1024**2)
int4_mb = compute_model_weight_bytes(q_int4) / (1024**2)
print(f"FP32: {fp32_mb:.2f} MB -> INT4: {int4_mb:.2f} MB ({fp32_mb / int4_mb:.2f}x)")

# Layer-wise SQNR and cosine similarity diagnostics
layer_metrics = summarize_quantization_error(model, q_int4)
for name, m in list(layer_metrics.items())[:3]:
    print(f"{name}: SQNR={m.sqnr_db:.2f} dB, RMSE={m.rmse:.5f}, cos={m.cosine_similarity:.5f}")
```

### 2. Low-Level Quantizers & 4-Bit Packing

```python
import torch
from quant_bench import (
    GroupWiseInt4Quantizer,
    SymmetricInt8Quantizer,
    compute_weight_error,
    pack_int4,
    unpack_int4,
)

weight = torch.randn(256, 512)

int8_q = SymmetricInt8Quantizer(granularity="per_channel")
q8 = int8_q.quantize(weight)
err8 = compute_weight_error(weight, int8_q.dequantize(q8))

int4_q = GroupWiseInt4Quantizer(group_size=32)
q4 = int4_q.quantize(weight)  # q4.qweight_packed is torch.uint8 (256, 256)
err4 = compute_weight_error(weight, int4_q.dequantize(q4))
```

### 3. ONNX Export & Numerical Parity Verification

```python
from quant_bench import build_benchmark_model, export_to_onnx, verify_onnx_parity

model, sample_input = build_benchmark_model("transformer", batch_size=8)
onnx_path = export_to_onnx(model, sample_input, "artifacts/transformer.onnx")
parity = verify_onnx_parity(model, onnx_path, sample_input, atol=1e-4, rtol=1e-3)
assert parity.passed
print(f"Max abs diff: {parity.max_abs_diff:.2e}, Top-1 agreement: {parity.top1_agreement_pct:.1f}%")
```

### 4. End-to-End Benchmark Suite

```python
from quant_bench import (
    build_benchmark_model,
    format_json_report,
    format_markdown_table,
    run_benchmark_suite,
)

model, sample_input = build_benchmark_model("transformer", batch_size=16)
report = run_benchmark_suite(model, sample_input, model_name="transformer", group_size=32)
print(format_markdown_table(report))
json_payload = format_json_report(report)
```

## Project Structure

```text
model-quantization-onnx-bench/
├── .github/workflows/ci.yml       # Ruff + Pytest CI on Python 3.11 & 3.12
├── examples/
│   └── benchmark_transformer.py   # End-to-end Transformer quantization + ONNX demo
├── src/quant_bench/
│   ├── __init__.py                # Public package exports
│   ├── quantizers.py              # INT8/INT4 quantizers, bit-packing, SQNR, quantize_model
│   ├── models.py                  # Deterministic BenchmarkMLP & BenchmarkTransformer
│   ├── onnx_export.py             # PyTorch -> ONNX export & ONNX Runtime parity helper
│   ├── benchmark.py               # Compression, drift, latency benchmarking & formatters
│   └── cli.py                     # `quant-bench` CLI
├── tests/
│   ├── test_quantizers.py         # INT8/INT4, bit-packing, SQNR, skip_modules tests
│   ├── test_benchmark.py          # Drift, latency, suite, report, and CLI tests
│   └── test_onnx_export.py        # ONNX export, dynamic batch, and ORT parity tests
├── LICENSE                        # MIT License
└── pyproject.toml                 # Package metadata, Ruff & Pytest configuration
```

## Development & Testing

```bash
# Lint with Ruff
ruff check src tests examples

# Run full Pytest suite
pytest -v
```

## License

MIT License — Copyright (c) 2026 Krishna Bairagi. See [LICENSE](LICENSE).

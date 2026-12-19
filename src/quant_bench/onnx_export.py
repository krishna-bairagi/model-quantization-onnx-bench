"""PyTorch to ONNX export and ONNX Runtime numerical parity verification."""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict


def is_onnx_available() -> bool:
    """Return True if the `onnx` package is importable."""
    return importlib.util.find_spec("onnx") is not None


def is_onnxruntime_available() -> bool:
    """Return True if the `onnxruntime` package is importable."""
    return importlib.util.find_spec("onnxruntime") is not None


ONNX_AVAILABLE: bool = is_onnx_available()
ORT_AVAILABLE: bool = is_onnxruntime_available()


class OnnxParityReport(BaseModel):
    """Numerical parity diagnostics between PyTorch FP32 and ONNX Runtime outputs."""

    model_config = ConfigDict(frozen=True)

    onnx_path: str
    opset_version: int
    file_size_bytes: int
    max_abs_diff: float
    mean_abs_diff: float
    mse: float
    cosine_similarity: float
    top1_agreement_pct: float
    passed: bool
    atol: float
    rtol: float


def _require_onnx() -> Any:
    try:
        import onnx
    except ImportError as exc:
        raise ImportError(
            "ONNX export requires the optional 'onnx' package. "
            "Install with: pip install 'model-quantization-onnx-bench[onnx]'"
        ) from exc
    return onnx


def _require_onnxruntime() -> Any:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError(
            "ONNX Runtime inference requires the optional 'onnxruntime' package. "
            "Install with: pip install 'model-quantization-onnx-bench[onnx]'"
        ) from exc
    return ort


def export_to_onnx(
    model: nn.Module,
    sample_input: torch.Tensor,
    output_path: str | Path,
    opset_version: int = 18,
    dynamic_batch: bool = True,
    validate: bool = True,
) -> Path:
    """Export an eval-mode PyTorch module to an ONNX file.

    Uses PyTorch's modern `torch.export` (`dynamo=True`) ONNX exporter when available with
    `onnxscript` and `opset_version >= 18`, falling back cleanly to the TorchScript exporter on
    older environments or opsets.

    Args:
        model: PyTorch model taking a single tensor input and returning a single tensor output.
        sample_input: Representative input tensor used to trace the graph.
        output_path: Destination `.onnx` path.
        opset_version: Target ONNX opset version (default 18).
        dynamic_batch: If True, marks axis 0 as a dynamic `"batch_size"` dimension.
        validate: If True and `onnx` is installed, validates the exported protobuf graph.

    Returns:
        Resolved Path to the written ONNX file.
    """
    onnx_mod = _require_onnx()
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model_eval = model.eval()
    sample_cpu = sample_input.detach().cpu()

    export_params = inspect.signature(torch.onnx.export).parameters
    use_dynamo = (
        "dynamo" in export_params
        and opset_version >= 18
        and importlib.util.find_spec("onnxscript") is not None
        and hasattr(torch, "export")
    )

    if use_dynamo:
        dynamo_kwargs: dict[str, Any] = {
            "input_names": ["input"],
            "output_names": ["output"],
            "opset_version": opset_version,
            "dynamo": True,
        }
        if "external_data" in export_params:
            dynamo_kwargs["external_data"] = False
        if dynamic_batch and "dynamic_shapes" in export_params:
            batch_dim = torch.export.Dim("batch_size", min=1)
            dynamo_kwargs["dynamic_shapes"] = ({0: batch_dim},)

        with torch.no_grad():
            torch.onnx.export(model_eval, (sample_cpu,), str(out_path), **dynamo_kwargs)
    else:
        dynamic_axes = (
            {"input": {0: "batch_size"}, "output": {0: "batch_size"}} if dynamic_batch else None
        )
        legacy_kwargs: dict[str, Any] = {
            "input_names": ["input"],
            "output_names": ["output"],
            "opset_version": opset_version,
            "do_constant_folding": True,
            "dynamic_axes": dynamic_axes,
        }
        if "dynamo" in export_params:
            legacy_kwargs["dynamo"] = False

        with torch.no_grad():
            torch.onnx.export(model_eval, (sample_cpu,), str(out_path), **legacy_kwargs)

    if validate:
        onnx_model = onnx_mod.load(str(out_path))
        onnx_mod.checker.check_model(onnx_model)

    return out_path.resolve()


def create_ort_session(
    onnx_path: str | Path,
    providers: list[str] | None = None,
    intra_op_num_threads: int | None = None,
) -> Any:
    """Create an ONNX Runtime `InferenceSession` for CPU benchmarking and parity checks."""
    ort = _require_onnxruntime()
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if intra_op_num_threads is not None:
        sess_options.intra_op_num_threads = intra_op_num_threads

    chosen_providers = providers or ["CPUExecutionProvider"]
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_options,
        providers=chosen_providers,
    )


def run_onnx_inference(
    session: Any,
    sample_input: torch.Tensor | np.ndarray,
) -> np.ndarray:
    """Execute a forward pass on an ONNX Runtime session and return the primary output array."""
    if isinstance(sample_input, torch.Tensor):
        input_np = sample_input.detach().cpu().numpy()
    else:
        input_np = np.asarray(sample_input)

    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: input_np})
    return np.asarray(outputs[0])


def verify_onnx_parity(
    model: nn.Module,
    onnx_path: str | Path,
    sample_input: torch.Tensor,
    opset_version: int = 18,
    atol: float = 1e-4,
    rtol: float = 1e-3,
) -> OnnxParityReport:
    """Verify numerical parity between PyTorch FP32 execution and an exported ONNX model.

    Args:
        model: Reference PyTorch FP32 model.
        onnx_path: Path to the exported `.onnx` model.
        sample_input: Input tensor for comparing PyTorch and ONNX Runtime outputs.
        opset_version: Opset version recorded in the parity report.
        atol: Absolute tolerance for `np.allclose`.
        rtol: Relative tolerance for `np.allclose`.

    Returns:
        OnnxParityReport summarizing numerical agreement and pass/fail status.
    """
    path = Path(onnx_path)
    if not path.exists():
        raise FileNotFoundError(f"ONNX file not found: {path}")

    session = create_ort_session(path)
    model_eval = model.eval()
    sample_cpu = sample_input.detach().cpu()

    with torch.no_grad():
        torch_out = model_eval(sample_cpu).detach().cpu().numpy()
    ort_out = run_onnx_inference(session, sample_cpu)

    diff = np.abs(torch_out.astype(np.float64) - ort_out.astype(np.float64))
    max_abs_diff = float(np.max(diff))
    mean_abs_diff = float(np.mean(diff))
    mse = float(np.mean(diff * diff))

    flat_a = torch_out.astype(np.float64).reshape(-1)
    flat_b = ort_out.astype(np.float64).reshape(-1)
    norm_a = float(np.linalg.norm(flat_a))
    norm_b = float(np.linalg.norm(flat_b))
    if norm_a == 0.0 and norm_b == 0.0:
        cosine_sim = 1.0
    elif norm_a == 0.0 or norm_b == 0.0:
        cosine_sim = 0.0
    else:
        cosine_sim = float(np.dot(flat_a, flat_b) / (norm_a * norm_b))
        cosine_sim = max(-1.0, min(1.0, cosine_sim))

    if torch_out.ndim >= 2 and torch_out.shape[-1] > 1:
        top1_torch = np.argmax(torch_out, axis=-1)
        top1_ort = np.argmax(ort_out, axis=-1)
        top1_agreement_pct = float(np.mean(top1_torch == top1_ort) * 100.0)
    else:
        top1_agreement_pct = 100.0

    passed = bool(np.allclose(torch_out, ort_out, atol=atol, rtol=rtol))

    return OnnxParityReport(
        onnx_path=str(path.resolve()),
        opset_version=opset_version,
        file_size_bytes=path.stat().st_size,
        max_abs_diff=max_abs_diff,
        mean_abs_diff=mean_abs_diff,
        mse=mse,
        cosine_similarity=cosine_sim,
        top1_agreement_pct=top1_agreement_pct,
        passed=passed,
        atol=atol,
        rtol=rtol,
    )

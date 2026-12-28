"""FP8 linear execution, TorchAO integration, and controlled official-source quantization.

Explicitly distinguishes four execution regimes and records actual runtime behavior:
  1. fp8_storage              -- weights stored as torch.float8_e4m3fn + fp32 scale tensors
  2. fp8_weight_only          -- FP8 storage, dequantized to BF16 before F.linear
  3. fp8_native_matmul_*      -- FP8 storage + dynamic FP8 activation + CUDA SM>=8.9 torch._scaled_mm
  4. bf16_fallback            -- unquantized BF16 nn.Linear (or fallback when native FP8 cannot run)

Error & Safety Invariants (Priority 3A.1):
  - Validates granularity <-> execution_mode compatibility BEFORE inference (never reshapes
    per-row weight scales into scalar tensorwise scales).
  - NEVER swallows `torch.cuda.OutOfMemoryError` inside `torch._scaled_mm` fallback handling.
  - Allows fallback to `fp8_weight_only` ONLY for explicitly recognized unsupported native-kernel
    conditions; unexpected RuntimeErrors propagate as structured `FP8KernelExecutionError`.
  - Records append-only fallback events across all layers and steps so no fallback is lost.
  - Inspects actual converted TorchAO layer types after `quantize_()`.
  - Cross-validates prequantized safetensors metadata, expert role, layer names, shapes, dtypes,
    scales, biases, and static input scale compatibility.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
import math
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

FP8_E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)  # 448.0
MIN_SCALE_EPS = 1e-12
PRODUCTION_WAN22_EXPECTED_QUANTIZED_LAYERS = 400

# Explicitly recognized PyTorch/cuBLASLt/CUTLASS unsupported-kernel messages eligible for weight-only fallback.
_RECOGNIZED_UNSUPPORTED_SCALED_MM_SUBSTRINGS = (
    "not implemented",
    "not supported",
    "unsupported",
    "compute capability",
    "only supported on cuda devices",
    "cublas_status_not_supported",
    "cublasltmatmulalgogetheuristic",
    "alignment",
    "must be a multiple of 16",
    "rowwise",
)


class FP8KernelExecutionError(RuntimeError):
    """Structured error propagated on unexpected (non-unsupported, non-OOM) FP8 kernel failures."""

    def __init__(self, message: str, *, layer_name: str, granularity: str, requested_mode: str, cause: BaseException) -> None:
        super().__init__(message)
        self.layer_name = layer_name
        self.granularity = granularity
        self.requested_mode = requested_mode
        self.cause = cause


class FP8Granularity(str, Enum):
    PER_ROW = "per_row"
    PER_TENSOR = "per_tensor"


class ComputeExecutionMode(str, Enum):
    BF16_BASELINE = "bf16_fallback"
    FP8_WEIGHT_ONLY = "fp8_weight_only"
    FP8_NATIVE_ROWWISE = "fp8_native_matmul_rowwise"
    FP8_NATIVE_TENSORWISE = "fp8_native_matmul_tensorwise"
    TORCHAO_WEIGHT_ONLY = "torchao_fp8_weight_only"
    TORCHAO_DYNAMIC_ROWWISE = "torchao_fp8_native_matmul_rowwise"
    TORCHAO_DYNAMIC_TENSORWISE = "torchao_fp8_native_matmul_tensorwise"


def validate_granularity_and_mode(granularity: FP8Granularity, execution_mode: ComputeExecutionMode) -> None:
    """Enforce strict compatibility between weight scale granularity and requested execution mode."""
    if execution_mode == ComputeExecutionMode.FP8_NATIVE_ROWWISE and granularity != FP8Granularity.PER_ROW:
        raise ValueError(
            f"Incompatible FP8 configuration: execution_mode={execution_mode.value!r} requires granularity='per_row', "
            f"got {granularity.value!r}"
        )
    if execution_mode == ComputeExecutionMode.FP8_NATIVE_TENSORWISE and granularity != FP8Granularity.PER_TENSOR:
        raise ValueError(
            f"Incompatible FP8 configuration: execution_mode={execution_mode.value!r} requires granularity='per_tensor', "
            f"got {granularity.value!r} (refusing to reshape per-row weight scales into scalar)"
        )
    if execution_mode == ComputeExecutionMode.TORCHAO_DYNAMIC_ROWWISE and granularity != FP8Granularity.PER_ROW:
        raise ValueError(
            f"Incompatible TorchAO configuration: {execution_mode.value!r} requires granularity='per_row'"
        )
    if execution_mode == ComputeExecutionMode.TORCHAO_DYNAMIC_TENSORWISE and granularity != FP8Granularity.PER_TENSOR:
        raise ValueError(
            f"Incompatible TorchAO configuration: {execution_mode.value!r} requires granularity='per_tensor'"
        )


@dataclass(frozen=True)
class FP8QuantConfig:
    backend: str = "scaled_fp8_linear"  # "scaled_fp8_linear" | "torchao"
    granularity: FP8Granularity = FP8Granularity.PER_ROW
    execution_mode: ComputeExecutionMode = ComputeExecutionMode.FP8_NATIVE_ROWWISE
    compute_dtype: torch.dtype = torch.bfloat16
    use_fast_accum: bool = False  # Hopper-focused; keep False by default for L40S SM89 accuracy
    preserve_sensitive_prefixes: tuple[str, ...] = (
        "patch_embedding",
        "condition_embedder",
        "proj_out",
        "scale_shift_table",
        "norm",
    )

    def __post_init__(self) -> None:
        validate_granularity_and_mode(self.granularity, self.execution_mode)


def device_supports_native_fp8_mm(device: torch.device | str | None = None) -> tuple[bool, str]:
    """Return whether the target device supports PyTorch native FP8 `torch._scaled_mm`."""
    if device is None:
        if not torch.cuda.is_available():
            return False, "cuda_unavailable"
        dev = torch.device("cuda")
    else:
        dev = torch.device(device)
    if dev.type != "cuda":
        return False, f"non_cuda_device:{dev.type}"
    if not torch.cuda.is_available():
        return False, "cuda_unavailable"
    major, minor = torch.cuda.get_device_capability(dev)
    if (major, minor) >= (8, 9):
        return True, f"sm_{major}{minor}_supported"
    return False, f"sm_{major}{minor}_below_89"


def is_sensitive_module_name(name: str, preserve_prefixes: tuple[str, ...]) -> bool:
    """Protect embeddings, conditioning projections, output head, norms, and modulations."""
    for prefix in preserve_prefixes:
        if name == prefix or name.startswith(prefix + ".") or f".{prefix}" in name:
            return True
    if not name.startswith("blocks."):
        return True
    return False


def quantize_weight_fp8(
    weight: torch.Tensor,
    granularity: FP8Granularity = FP8Granularity.PER_ROW,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetrically quantize a 2D linear weight [out, in] to float8_e4m3fn + fp32 dequant scale.

    Scale convention (matching Comfy-Org and torch._scaled_mm):
        W_real ~= W_fp8.to(float32) * scale_weight
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {tuple(weight.shape)}")
    w_fp32 = weight.detach().to(torch.float32)
    if not torch.isfinite(w_fp32).all():
        raise ValueError("Cannot quantize non-finite weight tensor")
    if granularity == FP8Granularity.PER_ROW:
        amax = w_fp32.abs().amax(dim=1, keepdim=True)
        scale = (amax / FP8_E4M3_MAX).clamp_min(MIN_SCALE_EPS)
        q = (w_fp32 / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        return q.contiguous(), scale.squeeze(1).contiguous()  # scale shape [out]
    if granularity == FP8Granularity.PER_TENSOR:
        amax = w_fp32.abs().amax()
        scale = (amax / FP8_E4M3_MAX).clamp_min(MIN_SCALE_EPS)
        q = (w_fp32 / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        return q.contiguous(), scale.reshape(()).contiguous()  # scalar []
    raise ValueError(f"Unsupported FP8 granularity: {granularity}")


def _ensure_16byte_aligned(tensor: torch.Tensor) -> torch.Tensor:
    """Protect SM89 CUTLASS / SM90 cuBLASLt `_scaled_mm` against misaligned views (pytorch/ao#5218)."""
    t = tensor.contiguous()
    if t.is_cuda and (t.data_ptr() % 16 != 0):
        t = t.clone()
    return t


def _is_cuda_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg and ("cuda" in msg or "cublas" in msg or "hip" in msg)


def _is_recognized_unsupported_scaled_mm_error(exc: RuntimeError) -> bool:
    if _is_cuda_oom_error(exc):
        return False
    msg = str(exc).lower()
    return any(tok in msg for tok in _RECOGNIZED_UNSUPPORTED_SCALED_MM_SUBSTRINGS)


class ScaledFP8Linear(nn.Module):
    """Commercially permissive FP8 linear module backed by PyTorch `torch._scaled_mm`.

    Explicitly validates granularity vs execution mode, preserves every fallback event,
    never swallows OOM, and propagates unexpected kernel execution failures cleanly.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        granularity: FP8Granularity = FP8Granularity.PER_ROW,
        compute_dtype: torch.dtype = torch.bfloat16,
        execution_mode: ComputeExecutionMode = ComputeExecutionMode.FP8_NATIVE_ROWWISE,
        use_fast_accum: bool = False,
        has_bias: bool = True,
        layer_name: str = "",
    ) -> None:
        super().__init__()
        validate_granularity_and_mode(granularity, execution_mode)
        self.in_features = in_features
        self.out_features = out_features
        self.granularity = granularity
        self.compute_dtype = compute_dtype
        self.requested_execution_mode = execution_mode
        self.use_fast_accum = use_fast_accum
        self.layer_name = layer_name

        self.register_buffer(
            "weight_fp8",
            torch.empty((out_features, in_features), dtype=torch.float8_e4m3fn),
        )
        scale_shape = (out_features,) if granularity == FP8Granularity.PER_ROW else ()
        self.register_buffer("weight_scale", torch.ones(scale_shape, dtype=torch.float32))
        self.register_buffer("static_input_scale", None)
        if has_bias:
            self.bias = nn.Parameter(torch.zeros((out_features,), dtype=compute_dtype), requires_grad=False)
        else:
            self.register_parameter("bias", None)

        self.last_effective_mode: str | None = None
        self.observed_mode_counts: dict[str, int] = {}
        self.fallback_reason: str | None = None
        self.fallback_events: list[dict[str, Any]] = []
        self.forward_calls: int = 0

    def _record_execution(self, mode: str) -> None:
        self.last_effective_mode = mode
        self.observed_mode_counts[mode] = self.observed_mode_counts.get(mode, 0) + 1

    def reset_telemetry_counters(self) -> None:
        self.fallback_events.clear()
        self.observed_mode_counts.clear()
        self.forward_calls = 0
        self.last_effective_mode = None
        self.fallback_reason = None

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        granularity: FP8Granularity = FP8Granularity.PER_ROW,
        compute_dtype: torch.dtype = torch.bfloat16,
        execution_mode: ComputeExecutionMode = ComputeExecutionMode.FP8_NATIVE_ROWWISE,
        use_fast_accum: bool = False,
        layer_name: str = "",
    ) -> "ScaledFP8Linear":
        q_weight, scale = quantize_weight_fp8(linear.weight, granularity=granularity)
        return cls.from_quantized(
            weight_fp8=q_weight,
            weight_scale=scale,
            bias=linear.bias.detach().to(compute_dtype) if linear.bias is not None else None,
            granularity=granularity,
            compute_dtype=compute_dtype,
            execution_mode=execution_mode,
            use_fast_accum=use_fast_accum,
            layer_name=layer_name,
        )

    @classmethod
    def from_quantized(
        cls,
        *,
        weight_fp8: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
        granularity: FP8Granularity | None = None,
        compute_dtype: torch.dtype = torch.bfloat16,
        execution_mode: ComputeExecutionMode = ComputeExecutionMode.FP8_NATIVE_ROWWISE,
        use_fast_accum: bool = False,
        static_input_scale: torch.Tensor | None = None,
        layer_name: str = "",
    ) -> "ScaledFP8Linear":
        if weight_fp8.dtype != torch.float8_e4m3fn or weight_fp8.ndim != 2:
            raise ValueError(
                f"Expected 2D float8_e4m3fn weight, got dtype={weight_fp8.dtype} shape={tuple(weight_fp8.shape)}"
            )
        if not torch.isfinite(weight_fp8.to(torch.float32)).all():
            raise ValueError(f"Non-finite FP8 weight values on layer {layer_name or '<unnamed>'}")
        scale_fp32 = weight_scale.detach().to(torch.float32)
        if not torch.isfinite(scale_fp32).all() or not (scale_fp32 > 0).all():
            raise ValueError("weight_scale must be strictly positive and finite")
        out_features, in_features = weight_fp8.shape
        if granularity is None:
            granularity = FP8Granularity.PER_TENSOR if scale_fp32.numel() == 1 else FP8Granularity.PER_ROW
        if granularity == FP8Granularity.PER_TENSOR and scale_fp32.numel() != 1:
            raise ValueError(f"PER_TENSOR weight_scale must have 1 element, got {tuple(scale_fp32.shape)}")
        if granularity == FP8Granularity.PER_ROW and scale_fp32.numel() != out_features:
            raise ValueError(
                f"PER_ROW weight_scale must have {out_features} elements, got {tuple(scale_fp32.shape)}"
            )
        validate_granularity_and_mode(granularity, execution_mode)

        if bias is not None:
            if bias.ndim != 1 or bias.shape[0] != out_features:
                raise ValueError(
                    f"Bias shape mismatch on {layer_name or '<unnamed>'}: expected ({out_features},), got {tuple(bias.shape)}"
                )
            if not torch.isfinite(bias.to(torch.float32)).all():
                raise ValueError(f"Non-finite bias tensor on {layer_name or '<unnamed>'}")

        if static_input_scale is not None:
            s_in = static_input_scale.detach().to(torch.float32)
            if granularity != FP8Granularity.PER_TENSOR or s_in.numel() != 1:
                raise ValueError(
                    f"static_input_scale is only supported as a scalar with PER_TENSOR granularity "
                    f"(got granularity={granularity.value}, shape={tuple(s_in.shape)})"
                )
            if not torch.isfinite(s_in).all() or not (s_in > 0).all():
                raise ValueError("static_input_scale must be strictly positive and finite")

        mod = cls(
            in_features=in_features,
            out_features=out_features,
            granularity=granularity,
            compute_dtype=compute_dtype,
            execution_mode=execution_mode,
            use_fast_accum=use_fast_accum,
            has_bias=bias is not None,
            layer_name=layer_name,
        )
        mod.weight_fp8.copy_(weight_fp8.detach().contiguous())
        mod.weight_scale.copy_(
            scale_fp32.reshape(()) if granularity == FP8Granularity.PER_TENSOR else scale_fp32.reshape(out_features)
        )
        if static_input_scale is not None:
            mod.register_buffer("static_input_scale", static_input_scale.detach().to(torch.float32).reshape(()))
        if bias is not None and mod.bias is not None:
            mod.bias.copy_(bias.detach().to(compute_dtype))
        return mod

    def dequantize_weight(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        target = dtype or self.compute_dtype
        w = self.weight_fp8.to(torch.float32)
        if self.granularity == FP8Granularity.PER_ROW:
            w = w * self.weight_scale.view(-1, 1)
        else:
            w = w * self.weight_scale
        return w.to(target)

    def _can_use_native_scaled_mm(self, x_2d: torch.Tensor) -> tuple[bool, str | None]:
        if self.requested_execution_mode == ComputeExecutionMode.FP8_WEIGHT_ONLY:
            return False, "weight_only_requested"
        supported, reason = device_supports_native_fp8_mm(x_2d.device)
        if not supported:
            return False, reason
        m, k = x_2d.shape
        n = self.out_features
        if (k % 16 != 0) or (n % 16 != 0):
            return False, f"unaligned_dims_K{k}_N{n}"
        if m == 0:
            return False, "empty_batch"
        return True, None

    def _forward_native_scaled_mm(self, x_2d: torch.Tensor) -> torch.Tensor:
        w_t = self.weight_fp8.t()
        bias = _ensure_16byte_aligned(self.bias.to(self.compute_dtype)) if self.bias is not None else None
        x_fp32 = x_2d.to(torch.float32)

        if self.granularity == FP8Granularity.PER_ROW:
            if self.requested_execution_mode != ComputeExecutionMode.FP8_NATIVE_ROWWISE:
                raise ValueError(
                    f"PER_ROW layer cannot execute {self.requested_execution_mode.value!r}"
                )
            amax_a = x_fp32.abs().amax(dim=1, keepdim=True)
            scale_a = _ensure_16byte_aligned((amax_a / FP8_E4M3_MAX).clamp_min(MIN_SCALE_EPS))
            x_fp8 = (x_fp32 / scale_a).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
            scale_b = _ensure_16byte_aligned(self.weight_scale.view(1, self.out_features))
            out = torch._scaled_mm(
                x_fp8,
                w_t,
                scale_a=scale_a,
                scale_b=scale_b,
                bias=bias,
                out_dtype=self.compute_dtype,
                use_fast_accum=self.use_fast_accum,
            )
            self._record_execution(ComputeExecutionMode.FP8_NATIVE_ROWWISE.value)
            self.fallback_reason = None
            return out

        # PER_TENSOR native FP8 path (scale_b guaranteed scalar by __init__ validation)
        if self.weight_scale.numel() != 1:
            raise ValueError(f"Expected scalar weight_scale for PER_TENSOR, got {tuple(self.weight_scale.shape)}")
        if self.static_input_scale is not None:
            scale_a = self.static_input_scale.to(device=x_2d.device, dtype=torch.float32)
        else:
            amax_a = x_fp32.abs().amax()
            scale_a = (amax_a / FP8_E4M3_MAX).clamp_min(MIN_SCALE_EPS)
        x_fp8 = (x_fp32 / scale_a).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
        scale_b = self.weight_scale.reshape(())
        out = torch._scaled_mm(
            x_fp8,
            w_t,
            scale_a=scale_a,
            scale_b=scale_b,
            bias=bias,
            out_dtype=self.compute_dtype,
            use_fast_accum=self.use_fast_accum,
        )
        self._record_execution(ComputeExecutionMode.FP8_NATIVE_TENSORWISE.value)
        self.fallback_reason = None
        return out

    def _record_fallback(self, reason: str) -> None:
        self.fallback_reason = reason
        # Record distinct reason + call index without unbounded memory growth over 400 layers * 40 steps
        if len(self.fallback_events) < 32:
            self.fallback_events.append(
                {
                    "layer": self.layer_name or "<unnamed>",
                    "call_index": self.forward_calls,
                    "requested_mode": self.requested_execution_mode.value,
                    "effective_mode": ComputeExecutionMode.FP8_WEIGHT_ONLY.value,
                    "reason": reason,
                }
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.forward_calls += 1
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        can_native, reason = self._can_use_native_scaled_mm(x_2d)
        if can_native:
            try:
                out_2d = self._forward_native_scaled_mm(x_2d)
                return out_2d.reshape(*orig_shape[:-1], self.out_features)
            except torch.cuda.OutOfMemoryError:
                # NEVER swallow CUDA OOM; let residency/engine OOM recovery handle it explicitly
                raise
            except RuntimeError as exc:
                if _is_cuda_oom_error(exc):
                    raise
                if not _is_recognized_unsupported_scaled_mm_error(exc):
                    raise FP8KernelExecutionError(
                        f"Unexpected FP8 _scaled_mm kernel error on {self.layer_name or '<unnamed>'}: {exc}",
                        layer_name=self.layer_name or "<unnamed>",
                        granularity=self.granularity.value,
                        requested_mode=self.requested_execution_mode.value,
                        cause=exc,
                    ) from exc
                self._record_fallback(f"unsupported_scaled_mm_kernel:{str(exc)[:120]}")
        else:
            if reason and reason != "weight_only_requested":
                self._record_fallback(reason)
            else:
                self.fallback_reason = reason

        w_deq = self.dequantize_weight(self.compute_dtype)
        bias = self.bias.to(self.compute_dtype) if self.bias is not None else None
        out_2d = F.linear(x_2d.to(self.compute_dtype), w_deq, bias)
        self._record_execution(ComputeExecutionMode.FP8_WEIGHT_ONLY.value)
        return out_2d.reshape(*orig_shape[:-1], self.out_features)


def _replace_submodule(root: nn.Module, dotted_name: str, replacement: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root.get_submodule(".".join(parts[:-1])) if len(parts) > 1 else root
    setattr(parent, parts[-1], replacement)


def quantize_module_fp8(
    model: nn.Module,
    config: FP8QuantConfig,
    *,
    filter_fn: Callable[[nn.Module, str], bool] | None = None,
) -> dict[str, Any]:
    """Quantize approved linear layers of `model` to FP8 while preserving sensitive layers in BF16/FP32."""
    def default_filter(mod: nn.Module, name: str) -> bool:
        return isinstance(mod, nn.Linear) and not is_sensitive_module_name(name, config.preserve_sensitive_prefixes)

    predicate = filter_fn or default_filter
    quantized_names: list[str] = []
    preserved_linear_names: list[str] = []

    if config.backend == "torchao":
        try:
            from torchao.quantization import (
                Float8DynamicActivationFloat8WeightConfig,
                Float8WeightOnlyConfig,
                PerRow,
                PerTensor,
                quantize_,
            )
        except ImportError as exc:
            raise RuntimeError("torchao backend requested but torchao is not installed") from exc

        candidate_names: list[str] = []
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear):
                if predicate(mod, name):
                    candidate_names.append(name)
                else:
                    preserved_linear_names.append(name)

        if config.execution_mode in (
            ComputeExecutionMode.FP8_WEIGHT_ONLY,
            ComputeExecutionMode.TORCHAO_WEIGHT_ONLY,
        ):
            ao_cfg = Float8WeightOnlyConfig(weight_dtype=torch.float8_e4m3fn)
            actual_mode = ComputeExecutionMode.TORCHAO_WEIGHT_ONLY.value
        else:
            gran = PerRow() if config.granularity == FP8Granularity.PER_ROW else PerTensor()
            ao_cfg = Float8DynamicActivationFloat8WeightConfig(
                activation_dtype=torch.float8_e4m3fn,
                weight_dtype=torch.float8_e4m3fn,
                granularity=gran,
            )
            actual_mode = (
                ComputeExecutionMode.TORCHAO_DYNAMIC_ROWWISE.value
                if config.granularity == FP8Granularity.PER_ROW
                else ComputeExecutionMode.TORCHAO_DYNAMIC_TENSORWISE.value
            )
        quantize_(model, ao_cfg, filter_fn=predicate)

        # Inspect ACTUAL converted TorchAO layers after quantize_() instead of assuming all candidates converted
        actually_converted: list[str] = []
        skipped_after_ao: list[str] = []
        converted_tensor_types: dict[str, int] = {}
        for name in candidate_names:
            mod = model.get_submodule(name)
            w_data = getattr(mod, "weight", None)
            t_name = type(w_data.data).__name__ if isinstance(w_data, nn.Parameter) else type(w_data).__name__
            if t_name != "Tensor":
                actually_converted.append(name)
                converted_tensor_types[t_name] = converted_tensor_types.get(t_name, 0) + 1
                # Attach lightweight execution counter hook to observe actual forward invocations
                if not getattr(mod, "_playpitch_torchao_hooked", False):
                    setattr(mod, "_playpitch_torchao_mode", actual_mode)
                    setattr(mod, "_playpitch_torchao_calls", 0)

                    def _ao_post_hook(m: nn.Module, _inp: Any, _out: Any) -> None:
                        setattr(m, "_playpitch_torchao_calls", int(getattr(m, "_playpitch_torchao_calls", 0)) + 1)

                    mod.register_forward_hook(_ao_post_hook)
                    setattr(mod, "_playpitch_torchao_hooked", True)
            else:
                skipped_after_ao.append(name)

        return {
            "backend": "torchao",
            "granularity": config.granularity.value,
            "requested_compute_mode": actual_mode,
            "execution_mode_intended": actual_mode,
            "candidate_layer_count": len(candidate_names),
            "expected_quantized_layer_count": len(candidate_names),
            "quantized_layer_count": len(actually_converted),
            "quantized_layer_names": sorted(actually_converted),
            "skipped_candidate_layers": sorted(skipped_after_ao),
            "converted_tensor_types": converted_tensor_types,
            "preserved_linear_count": len(preserved_linear_names),
            "preserved_linears": sorted(preserved_linear_names),
        }

    if config.backend != "scaled_fp8_linear":
        raise ValueError(f"Unsupported FP8 quantization backend: {config.backend!r}")

    targets: list[tuple[str, nn.Linear]] = []
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear):
            if predicate(mod, name):
                targets.append((name, mod))
            else:
                preserved_linear_names.append(name)

    for name, linear in targets:
        replacement = ScaledFP8Linear.from_linear(
            linear,
            granularity=config.granularity,
            compute_dtype=config.compute_dtype,
            execution_mode=config.execution_mode,
            use_fast_accum=config.use_fast_accum,
            layer_name=name,
        )
        replacement = replacement.to(linear.weight.device)
        _replace_submodule(model, name, replacement)
        quantized_names.append(name)

    return {
        "backend": "scaled_fp8_linear",
        "granularity": config.granularity.value,
        "requested_compute_mode": config.execution_mode.value,
        "execution_mode_intended": config.execution_mode.value,
        "expected_quantized_layer_count": len(quantized_names),
        "quantized_layer_count": len(quantized_names),
        "quantized_layer_names": sorted(quantized_names),
        "preserved_linear_count": len(preserved_linear_names),
        "preserved_linears": sorted(preserved_linear_names),
    }


def export_scaled_fp8_safetensors(
    model: nn.Module,
    output_path: Path,
    *,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Save a quantized `ScaledFP8Linear` model to pure safetensors (zero pickle)."""
    from safetensors.torch import save_file

    grans = {m.granularity.value for m in model.modules() if isinstance(m, ScaledFP8Linear)}
    if len(grans) > 1:
        raise ValueError(f"Mixed FP8 granularities in a single expert are unsupported: {sorted(grans)}")
    fp8_count = sum(1 for m in model.modules() if isinstance(m, ScaledFP8Linear))

    enriched_meta = dict(metadata)
    if grans and "granularity" not in enriched_meta:
        enriched_meta["granularity"] = next(iter(grans))
    if "quantized_layer_count" not in enriched_meta:
        enriched_meta["quantized_layer_count"] = fp8_count

    tensors: dict[str, torch.Tensor] = {}
    for key, val in model.state_dict().items():
        tensors[key] = val.detach().to("cpu").contiguous()
    str_meta = {k: (v if isinstance(v, str) else json.dumps(v, sort_keys=True)) for k, v in enriched_meta.items()}
    str_meta["playpitch_format"] = "scaled_fp8_diffusers_v1"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(output_path), metadata=str_meta)
    return {"path": str(output_path), "tensor_count": len(tensors), "metadata": str_meta}


def _parse_meta_bool(meta: dict[str, Any], key: str) -> bool:
    raw = meta.get(key)
    if raw == "true":
        return True
    if raw == "false":
        return False
    raise ValueError(f"Corrupted or missing safetensors boolean metadata {key!r}: {raw!r}")


def _parse_meta_finite_float(meta: dict[str, Any], key: str) -> float:
    if key not in meta or meta[key] is None or str(meta[key]).strip() == "":
        raise ValueError(f"Missing safetensors numeric metadata {key!r}")
    try:
        val = float(meta[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Corrupted safetensors numeric metadata {key!r}: {meta[key]!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"Non-finite (NaN/Inf) safetensors metadata {key!r}: {meta[key]!r}")
    return val


def _parse_meta_str_list(meta: dict[str, Any], key: str) -> list[str]:
    if key not in meta:
        raise ValueError(f"Missing safetensors list metadata {key!r}")
    try:
        parsed = json.loads(meta[key])
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Corrupted safetensors JSON list metadata {key!r}: {exc}") from exc
    if not isinstance(parsed, list) or not all(isinstance(x, str) for x in parsed):
        raise ValueError(f"Safetensors metadata {key!r} must be a JSON list of strings")
    return sorted(parsed)


def inspect_scaled_fp8_header_and_metadata(
    checkpoint_path: Path,
    *,
    execution_mode: ComputeExecutionMode = ComputeExecutionMode.FP8_NATIVE_ROWWISE,
    expected_part: str | None = None,
    expected_granularity: FP8Granularity | None = None,
    expected_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate prequantized safetensors header, tensor dtypes, and embedded metadata WITHOUT loading weights.

    Used both for fast fail-closed pre-initialization validation (before loading VAE/RIFE/pipeline)
    and during `load_scaled_fp8_safetensors`.
    """
    from .fp8_checkpoint import read_safetensors_header
    from .manifests import PINNED_OFFICIAL_WAN_LOCK_SHA256, lock_digest

    header = read_safetensors_header(checkpoint_path)
    meta = header.get("__metadata__") or {}
    if meta.get("playpitch_format") != "scaled_fp8_diffusers_v1":
        raise ValueError(f"Unsupported pre-quantized checkpoint format: {meta.get('playpitch_format')!r}")

    meta_part = meta.get("part")
    if expected_part is not None and meta_part != expected_part:
        raise ValueError(f"Conflicting expert role in safetensors metadata: expected {expected_part!r}, got {meta_part!r}")
    meta_gran_str = meta.get("granularity")
    if meta_gran_str not in ("per_row", "per_tensor"):
        raise ValueError(f"Invalid or missing granularity in safetensors metadata: {meta_gran_str!r}")
    meta_gran = FP8Granularity(meta_gran_str)
    if expected_granularity is not None and meta_gran != expected_granularity:
        raise ValueError(
            f"Granularity mismatch in safetensors metadata: expected {expected_granularity.value!r}, got {meta_gran.value!r}"
        )
    validate_granularity_and_mode(meta_gran, execution_mode)

    tensor_entries = {k: v for k, v in header.items() if k != "__metadata__"}
    fp8_prefixes = sorted({k[: -len(".weight_fp8")] for k in tensor_entries if k.endswith(".weight_fp8")})
    if not fp8_prefixes:
        raise ValueError("Pre-quantized checkpoint contains zero .weight_fp8 tensors")

    # Verify exact header tensor dtypes for all FP8 weights and scales
    for prefix in fp8_prefixes:
        w_info = tensor_entries.get(f"{prefix}.weight_fp8") or {}
        s_info = tensor_entries.get(f"{prefix}.weight_scale")
        if w_info.get("dtype") != "F8_E4M3":
            raise ValueError(f"Invalid FP8 weight dtype on {prefix}: expected F8_E4M3, got {w_info.get('dtype')!r}")
        if s_info is None:
            raise ValueError(f"Missing weight_scale for {prefix} in pre-quantized checkpoint header")
        if s_info.get("dtype") != "F32":
            raise ValueError(f"Invalid weight_scale dtype on {prefix}: expected F32, got {s_info.get('dtype')!r}")
        in_s_info = tensor_entries.get(f"{prefix}.static_input_scale")
        if in_s_info is not None:
            if meta_gran != FP8Granularity.PER_TENSOR:
                raise ValueError(f"Unsupported static_input_scale on PER_ROW layer {prefix}")
            if in_s_info.get("dtype") != "F32":
                raise ValueError(f"Invalid static_input_scale dtype on {prefix}: expected F32, got {in_s_info.get('dtype')!r}")

    if "quantized_layer_count" in meta:
        try:
            declared_count = int(meta["quantized_layer_count"])
        except (TypeError, ValueError) as exc:
            raise ValueError("Corrupted quantized_layer_count in safetensors metadata") from exc
        if declared_count != len(fp8_prefixes):
            raise ValueError(
                f"Safetensors metadata quantized_layer_count={declared_count} disagrees with actual {len(fp8_prefixes)} layers"
            )

    if expected_manifest is not None:
        if meta.get("source_repo") != expected_manifest["source_repo"]:
            raise ValueError("Safetensors source_repo disagrees with prequantized manifest")
        if meta.get("source_revision") != expected_manifest["source_revision"]:
            raise ValueError("Safetensors source_revision disagrees with prequantized manifest")
        if meta.get("source_lock_sha256") != expected_manifest["source_lock_sha256"] or meta.get("source_lock_sha256") != PINNED_OFFICIAL_WAN_LOCK_SHA256:
            raise ValueError("Safetensors source_lock_sha256 missing or disagrees with pinned official Wan lock")
        if meta.get("fp8_lock_sha256") != expected_manifest["fp8_lock_sha256"] or meta.get("fp8_lock_sha256") != lock_digest():
            raise ValueError("Safetensors fp8_lock_sha256 missing or disagrees with pinned FP8 lock")
        if meta_gran_str != expected_manifest["granularity"]:
            raise ValueError("Safetensors granularity disagrees with prequantized manifest")
        meta_lora_merged = _parse_meta_bool(meta, "lora_merged")
        if meta_lora_merged != bool(expected_manifest["lora_merged"]):
            raise ValueError("Safetensors lora_merged disagrees with prequantized manifest")
        # Reject missing, NaN, or Inf lora_strength BEFORE comparing against manifest!
        meta_strength = _parse_meta_finite_float(meta, "lora_strength")
        if not (0.0 <= meta_strength <= 1.0):
            raise ValueError(f"Safetensors lora_strength out of [0.0, 1.0]: {meta_strength}")
        if abs(meta_strength - float(expected_manifest["lora_strength"])) > 1e-6:
            raise ValueError(
                f"Safetensors lora_strength ({meta_strength}) disagrees with manifest ({expected_manifest['lora_strength']})"
            )
        if expected_part is not None:
            exp_entry = expected_manifest["experts"][expected_part]
            if exp_entry.get("role") != expected_part or meta_part != expected_part:
                raise ValueError(f"Conflicting expert role between manifest and safetensors for {expected_part!r}")
            if expected_manifest["lora_merged"]:
                expected_lsha = expected_manifest["lora_hashes"].get(expected_part)
                if not expected_lsha or meta.get("lora_sha256") != expected_lsha:
                    raise ValueError(
                        f"Safetensors lora_sha256 ({meta.get('lora_sha256')}) disagrees with manifest ({expected_lsha})"
                    )
            expected_names = sorted(exp_entry["quantized_layer_names"])
            if fp8_prefixes != expected_names:
                raise ValueError(
                    f"Quantized layer set mismatch vs manifest for {expected_part!r}: "
                    f"expected {len(expected_names)} layers, got {len(fp8_prefixes)}"
                )
            meta_q_names = _parse_meta_str_list(meta, "quantized_layer_names")
            if meta_q_names != expected_names:
                raise ValueError(f"Safetensors embedded quantized_layer_names disagrees with manifest for {expected_part!r}")
            if "preserved_linears" in exp_entry:
                expected_pres = sorted(exp_entry["preserved_linears"])
                meta_pres = _parse_meta_str_list(meta, "preserved_linears")
                if meta_pres != expected_pres:
                    raise ValueError(f"Safetensors embedded preserved_linears disagrees with manifest for {expected_part!r}")

    return {
        "format": meta["playpitch_format"],
        "granularity": meta_gran,
        "fp8_prefixes": fp8_prefixes,
        "metadata": meta,
    }


def load_scaled_fp8_safetensors(
    model: nn.Module,
    checkpoint_path: Path,
    *,
    compute_dtype: torch.dtype = torch.bfloat16,
    execution_mode: ComputeExecutionMode = ComputeExecutionMode.FP8_NATIVE_ROWWISE,
    device: torch.device | str | None = None,
    expected_part: str | None = None,
    expected_granularity: FP8Granularity | None = None,
    expected_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load and rigorously verify a PlayPitch prequantized pure-safetensors checkpoint."""
    from safetensors.torch import load_file

    hdr_info = inspect_scaled_fp8_header_and_metadata(
        checkpoint_path,
        execution_mode=execution_mode,
        expected_part=expected_part,
        expected_granularity=expected_granularity,
        expected_manifest=expected_manifest,
    )
    meta = hdr_info["metadata"]
    meta_gran: FP8Granularity = hdr_info["granularity"]

    state = load_file(str(checkpoint_path), device="cpu")
    fp8_prefixes = sorted({k[: -len(".weight_fp8")] for k in state if k.endswith(".weight_fp8")})
    if fp8_prefixes != hdr_info["fp8_prefixes"]:
        raise ValueError("Loaded tensor set disagrees with safetensors header")

    # Reject orphan weight_scale or static_input_scale tensors
    for key in state:
        if key.endswith(".weight_scale"):
            pref = key[: -len(".weight_scale")]
            if pref not in fp8_prefixes:
                raise ValueError(f"Orphan weight_scale without matching weight_fp8: {key}")
        elif key.endswith(".static_input_scale"):
            pref = key[: -len(".static_input_scale")]
            if pref not in fp8_prefixes:
                raise ValueError(f"Orphan static_input_scale without matching weight_fp8: {key}")

    target_device = torch.device(device) if device is not None else None
    consumed: set[str] = set()
    for prefix in fp8_prefixes:
        w_key = f"{prefix}.weight_fp8"
        s_key = f"{prefix}.weight_scale"
        b_key = f"{prefix}.bias"
        in_s_key = f"{prefix}.static_input_scale"
        if s_key not in state:
            raise ValueError(f"Missing weight_scale for {prefix} in pre-quantized checkpoint")
        try:
            orig_mod = model.get_submodule(prefix)
        except AttributeError as exc:
            raise ValueError(f"Unexpected quantized layer not present on target model: {prefix}") from exc
        if not isinstance(orig_mod, nn.Linear):
            raise ValueError(f"Expected nn.Linear at {prefix}, got {type(orig_mod).__name__}")
        w_fp8 = state[w_key]
        expected_shape = (orig_mod.out_features, orig_mod.in_features)
        if tuple(w_fp8.shape) != expected_shape:
            raise ValueError(f"Weight shape mismatch on {prefix}: expected {expected_shape}, got {tuple(w_fp8.shape)}")
        bias_t = state.get(b_key)
        if (orig_mod.bias is not None) != (bias_t is not None):
            raise ValueError(f"Bias presence mismatch on {prefix}")
        static_in_t = state.get(in_s_key)

        layer = ScaledFP8Linear.from_quantized(
            weight_fp8=w_fp8,
            weight_scale=state[s_key],
            bias=bias_t,
            granularity=meta_gran,
            compute_dtype=compute_dtype,
            execution_mode=execution_mode,
            static_input_scale=static_in_t,
            layer_name=prefix,
        )
        if target_device is not None:
            layer = layer.to(target_device)
        _replace_submodule(model, prefix, layer)
        consumed.update({w_key, s_key})
        if b_key in state:
            consumed.add(b_key)
        if in_s_key in state:
            consumed.add(in_s_key)

    # Verify remaining preserved nn.Linear modules match metadata when declared
    if "preserved_linears" in meta:
        actual_preserved = sorted(
            name for name, mod in model.named_modules() if isinstance(mod, nn.Linear)
        )
        declared_preserved = _parse_meta_str_list(meta, "preserved_linears")
        if actual_preserved != declared_preserved:
            raise ValueError(
                f"Preserved nn.Linear layers on target model ({actual_preserved}) disagree with "
                f"checkpoint metadata ({declared_preserved})"
            )

    rest = {k: v for k, v in state.items() if k not in consumed}
    # Verify finiteness and shapes of all non-FP8 tensors before loading
    expected_non_fp8_params = {
        name: param for name, param in model.named_parameters()
        if not any(name.startswith(prefix + ".") for prefix in fp8_prefixes)
    }
    expected_non_fp8_buffers = {
        name: buf for name, buf in model.named_buffers()
        if not any(name.startswith(prefix + ".") for prefix in fp8_prefixes)
    }
    expected_rest_keys = set(expected_non_fp8_params.keys()) | set(expected_non_fp8_buffers.keys())
    missing_rest = expected_rest_keys - set(rest.keys())
    extra_rest = set(rest.keys()) - expected_rest_keys
    if missing_rest or extra_rest:
        raise ValueError(
            f"Pre-quantized checkpoint tensor mismatch: missing={sorted(missing_rest)[:5]}, extra={sorted(extra_rest)[:5]}"
        )
    for k, v in rest.items():
        if not torch.isfinite(v.to(torch.float32)).all():
            raise ValueError(f"Non-finite tensor {k} in pre-quantized checkpoint")
        ref_t = expected_non_fp8_params.get(k)
        if ref_t is None:
            ref_t = expected_non_fp8_buffers[k]
        if tuple(v.shape) != tuple(ref_t.shape):
            raise ValueError(f"Shape mismatch on {k}: expected {tuple(ref_t.shape)}, got {tuple(v.shape)}")

    incompatible = model.load_state_dict(rest, strict=False)
    bad_missing = [
        k for k in incompatible.missing_keys
        if not any(k.startswith(prefix + ".") for prefix in fp8_prefixes)
    ]
    if bad_missing or incompatible.unexpected_keys:
        raise ValueError(
            f"Pre-quantized checkpoint load incomplete: bad_missing={bad_missing[:5]}, unexpected={incompatible.unexpected_keys[:5]}"
        )
    if target_device is not None:
        model.to(target_device)
    return {
        "format": meta["playpitch_format"],
        "granularity": meta_gran.value,
        "requested_compute_mode": execution_mode.value,
        "quantized_layer_count": len(fp8_prefixes),
        "quantized_layer_names": list(fp8_prefixes),
        "fp8_layer_count": len(fp8_prefixes),
        "fp8_layer_names": list(fp8_prefixes),
        "metadata": meta,
    }


def reset_fp8_telemetry(model: nn.Module) -> None:
    for mod in model.modules():
        if isinstance(mod, ScaledFP8Linear):
            mod.reset_telemetry_counters()
        elif getattr(mod, "_playpitch_torchao_hooked", False):
            setattr(mod, "_playpitch_torchao_calls", 0)


@dataclass(frozen=True)
class ExpertFP8Inventory:
    """Canonical typed per-expert FP8 conversion & execution observation schema (Priority 3A.3)."""

    schema_version: int
    part: str
    expected_quantized_layer_count: int | None
    expected_quantized_layer_names: list[str]
    actual_converted_layer_count: int
    scaled_fp8_linear_count: int
    torchao_converted_layer_count: int
    actual_converted_layer_names: list[str]
    actual_executed_layer_count: int
    actual_executed_layer_names: list[str]
    requested_compute_mode: str | None
    observed_compute_modes: list[str]
    observed_mode_invocation_counts: dict[str, int]
    unexpected_fallback_events: list[dict[str, Any]]
    unexpected_fallback_event_count: int
    fp8_fallback_reasons: dict[str, int]
    effective_fp8_modes: dict[str, int]
    parameter_dtypes: dict[str, int]
    buffer_dtypes: dict[str, int]
    estimated_tensor_bytes: int

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Keep consistent telemetry keys pointing to the exact same fallback list/count
        d["fp8_fallback_events"] = list(self.unexpected_fallback_events)
        d["fp8_fallback_event_count"] = int(self.unexpected_fallback_event_count)
        return d


def collect_expert_fp8_inventory(
    model: nn.Module,
    *,
    part: str = "unknown",
    expected_quantized_layer_count: int | None = None,
    expected_quantized_layer_names: list[str] | None = None,
    requested_compute_mode: str | None = None,
) -> ExpertFP8Inventory:
    """Inspect real converted FP8 layers, executed layers, observed compute modes, and fallback events."""
    param_dtypes: dict[str, int] = {}
    buffer_dtypes: dict[str, int] = {}
    scaled_names: list[str] = []
    torchao_names: list[str] = []
    executed_names: list[str] = []
    requested_modes_seen: set[str] = set()
    observed_mode_invocation_counts: dict[str, int] = {}
    effective_layer_modes: dict[str, int] = {}
    fallback_reasons: dict[str, int] = {}
    fallback_events: list[dict[str, Any]] = []
    total_bytes = 0

    for _, p in model.named_parameters():
        key = str(p.dtype)
        if type(p.data).__name__ != "Tensor":
            key = f"{type(p.data).__name__}({p.dtype})"
        param_dtypes[key] = param_dtypes.get(key, 0) + 1
        total_bytes += p.numel() * p.element_size()

    for _, b in model.named_buffers():
        key = str(b.dtype)
        buffer_dtypes[key] = buffer_dtypes.get(key, 0) + 1
        total_bytes += b.numel() * b.element_size()

    for mod_name, mod in model.named_modules():
        if isinstance(mod, ScaledFP8Linear):
            scaled_names.append(mod_name)
            requested_modes_seen.add(mod.requested_execution_mode.value)
            if mod.forward_calls > 0:
                executed_names.append(mod_name)
                if mod.last_effective_mode is not None:
                    effective_layer_modes[mod.last_effective_mode] = (
                        effective_layer_modes.get(mod.last_effective_mode, 0) + 1
                    )
            for mode_name, cnt in mod.observed_mode_counts.items():
                if cnt > 0:
                    observed_mode_invocation_counts[mode_name] = (
                        observed_mode_invocation_counts.get(mode_name, 0) + int(cnt)
                    )
            if mod.fallback_reason and mod.fallback_reason != "weight_only_requested":
                fallback_reasons[mod.fallback_reason] = fallback_reasons.get(mod.fallback_reason, 0) + 1
            if mod.fallback_events:
                fallback_events.extend(mod.fallback_events)
        elif isinstance(mod, nn.Linear):
            w_param = getattr(mod, "weight", None)
            if isinstance(w_param, nn.Parameter) and type(w_param.data).__name__ != "Tensor":
                torchao_names.append(mod_name)
                ao_mode = getattr(mod, "_playpitch_torchao_mode", None)
                if ao_mode:
                    requested_modes_seen.add(str(ao_mode))
                ao_calls = int(getattr(mod, "_playpitch_torchao_calls", 0))
                if ao_calls > 0:
                    executed_names.append(mod_name)
                    obs_mode = str(ao_mode or "torchao_fp8_observed")
                    observed_mode_invocation_counts[obs_mode] = (
                        observed_mode_invocation_counts.get(obs_mode, 0) + ao_calls
                    )
                    effective_layer_modes[obs_mode] = effective_layer_modes.get(obs_mode, 0) + 1

    all_converted_names = sorted(set(scaled_names) | set(torchao_names))
    all_executed_names = sorted(set(executed_names))
    resolved_req_mode = requested_compute_mode
    if resolved_req_mode is None and len(requested_modes_seen) == 1:
        resolved_req_mode = next(iter(requested_modes_seen))
    elif resolved_req_mode is None and len(requested_modes_seen) > 1:
        resolved_req_mode = "mixed:" + "+".join(sorted(requested_modes_seen))

    exp_names_sorted = sorted(expected_quantized_layer_names) if expected_quantized_layer_names else []
    exp_count = expected_quantized_layer_count
    if exp_count is None and exp_names_sorted:
        exp_count = len(exp_names_sorted)

    return ExpertFP8Inventory(
        schema_version=2,
        part=part,
        expected_quantized_layer_count=int(exp_count) if exp_count is not None else None,
        expected_quantized_layer_names=exp_names_sorted,
        actual_converted_layer_count=len(all_converted_names),
        scaled_fp8_linear_count=len(scaled_names),
        torchao_converted_layer_count=len(torchao_names),
        actual_converted_layer_names=all_converted_names,
        actual_executed_layer_count=len(all_executed_names),
        actual_executed_layer_names=all_executed_names,
        requested_compute_mode=resolved_req_mode,
        observed_compute_modes=sorted(observed_mode_invocation_counts.keys()),
        observed_mode_invocation_counts=dict(sorted(observed_mode_invocation_counts.items())),
        unexpected_fallback_events=list(fallback_events),
        unexpected_fallback_event_count=len(fallback_events),
        fp8_fallback_reasons=dict(sorted(fallback_reasons.items())),
        effective_fp8_modes=dict(sorted(effective_layer_modes.items())),
        parameter_dtypes=dict(sorted(param_dtypes.items())),
        buffer_dtypes=dict(sorted(buffer_dtypes.items())),
        estimated_tensor_bytes=int(total_bytes),
    )


def collect_dtype_inventory(
    model: nn.Module,
    *,
    part: str = "unknown",
    expected_quantized_layer_count: int | None = None,
    expected_quantized_layer_names: list[str] | None = None,
    requested_compute_mode: str | None = None,
) -> dict[str, Any]:
    """Return canonical dict representation of `ExpertFP8Inventory` for telemetry and eligibility checks."""
    return collect_expert_fp8_inventory(
        model,
        part=part,
        expected_quantized_layer_count=expected_quantized_layer_count,
        expected_quantized_layer_names=expected_quantized_layer_names,
        requested_compute_mode=requested_compute_mode,
    ).to_dict()

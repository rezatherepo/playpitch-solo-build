"""Strict validation and Comfy-to-Diffusers conversion for Comfy-Org Wan 2.2 scaled FP8 checkpoints.

Key forensic findings verified against Comfy-Org/Wan-2.2 revision
5df3a4a3ed0628002308022198249dbbbd045d09:
- Exact tensor count: 1,908 tensors
  * 1,095 base Wan 2.2 weights/biases/norms/modulations (1-to-1 with Diffusers WanTransformer3DModel)
  * 406 scalar FP32 `.scale_weight` tensors (dequantization multiplier: W_real ~= W_fp8 * scale_weight)
  * 406 scalar FP32 `.scale_input` tensors (uncalibrated 1.0 in published Comfy-Org files)
  * 1 zero-length `scaled_fp8` marker tensor (`F8_E4M3`, shape `[0]`)
- Priority 3A.1 hardening:
  * Explicitly validates bias shapes and weight finiteness on all layers.
  * Preserves calibrated `scale_input` in compatible PER_TENSOR mode and explicitly REJECTS
    calibrated `scale_input` in incompatible PER_ROW execution mode (never silently discards).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import struct
from typing import Any

import torch
import torch.nn as nn

from .fp8_linear import (
    ComputeExecutionMode,
    FP8Granularity,
    ScaledFP8Linear,
    validate_granularity_and_mode,
)

COMFY_SCALED_FP8_TENSOR_COUNT = 1908
DIFFUSERS_WAN22_TENSOR_COUNT = 1095
COMFY_SCALED_LINEAR_COUNT = 406
TRANSFORMER_BLOCK_LINEAR_COUNT = 400
SENSITIVE_LINEAR_COUNT = 6

SENSITIVE_DIFFUSERS_MODULES = frozenset(
    {
        "patch_embedding",
        "condition_embedder.text_embedder.linear_1",
        "condition_embedder.text_embedder.linear_2",
        "condition_embedder.time_embedder.linear_1",
        "condition_embedder.time_embedder.linear_2",
        "condition_embedder.time_proj",
        "proj_out",
    }
)

_TOP_LEVEL_MAP = {
    "patch_embedding.weight": "patch_embedding.weight",
    "patch_embedding.bias": "patch_embedding.bias",
    "text_embedding.0.weight": "condition_embedder.text_embedder.linear_1.weight",
    "text_embedding.0.bias": "condition_embedder.text_embedder.linear_1.bias",
    "text_embedding.0": "condition_embedder.text_embedder.linear_1",
    "text_embedding.2.weight": "condition_embedder.text_embedder.linear_2.weight",
    "text_embedding.2.bias": "condition_embedder.text_embedder.linear_2.bias",
    "text_embedding.2": "condition_embedder.text_embedder.linear_2",
    "time_embedding.0.weight": "condition_embedder.time_embedder.linear_1.weight",
    "time_embedding.0.bias": "condition_embedder.time_embedder.linear_1.bias",
    "time_embedding.0": "condition_embedder.time_embedder.linear_1",
    "time_embedding.2.weight": "condition_embedder.time_embedder.linear_2.weight",
    "time_embedding.2.bias": "condition_embedder.time_embedder.linear_2.bias",
    "time_embedding.2": "condition_embedder.time_embedder.linear_2",
    "time_projection.1.weight": "condition_embedder.time_proj.weight",
    "time_projection.1.bias": "condition_embedder.time_proj.bias",
    "time_projection.1": "condition_embedder.time_proj",
    "head.head.weight": "proj_out.weight",
    "head.head.bias": "proj_out.bias",
    "head.head": "proj_out",
    "head.modulation": "scale_shift_table",
}

_ATTN_PROJ_MAP = {
    "q": "to_q",
    "k": "to_k",
    "v": "to_v",
    "o": "to_out.0",
}


class FP8CheckpointError(ValueError):
    """Raised when an FP8 checkpoint fails format, key, scale, or numerical validation."""


@dataclass(frozen=True)
class ComfyFP8HeaderSummary:
    total_tensors: int
    fp8_weight_count: int
    scale_weight_count: int
    scale_input_count: int
    has_scaled_fp8_marker: bool
    dtype_counts: dict[str, int]
    metadata: dict[str, Any] | None


def comfy_to_diffusers_key(key: str, *, num_blocks: int = 40) -> str | None:
    """Bijectively map a Comfy-Org Wan 2.2 tensor key to Diffusers WanTransformer3DModel naming."""
    if key == "scaled_fp8":
        return None
    if key.startswith("model.diffusion_model."):
        key = key[len("model.diffusion_model.") :]
    elif key.startswith("diffusion_model."):
        key = key[len("diffusion_model.") :]

    suffix = ""
    for candidate in (".scale_weight", ".scale_input"):
        if key.endswith(candidate):
            key = key[: -len(candidate)]
            suffix = candidate
            break

    if key in _TOP_LEVEL_MAP:
        return _TOP_LEVEL_MAP[key] + suffix

    if key.startswith("blocks."):
        parts = key.split(".")
        if len(parts) < 3 or not parts[1].isdigit():
            raise FP8CheckpointError(f"Malformed block key: {key}{suffix}")
        block_idx = int(parts[1])
        if not (0 <= block_idx < num_blocks):
            raise FP8CheckpointError(f"Block index out of range [0, {num_blocks}): {key}{suffix}")
        rest = ".".join(parts[2:])
        if rest == "modulation" and not suffix:
            return f"blocks.{block_idx}.scale_shift_table"
        if rest in ("norm3.weight", "norm3.bias") and not suffix:
            return f"blocks.{block_idx}.norm2." + rest.split(".", 1)[1]
        for src_attn, dst_attn in (("self_attn.", "attn1."), ("cross_attn.", "attn2.")):
            if rest.startswith(src_attn):
                sub = rest[len(src_attn) :]
                if sub in ("norm_q.weight", "norm_k.weight") and not suffix:
                    return f"blocks.{block_idx}.{dst_attn}{sub}"
                for p_src, p_dst in _ATTN_PROJ_MAP.items():
                    if sub == p_src and suffix:
                        return f"blocks.{block_idx}.{dst_attn}{p_dst}{suffix}"
                    if sub in (f"{p_src}.weight", f"{p_src}.bias") and not suffix:
                        return f"blocks.{block_idx}.{dst_attn}{p_dst}.{sub.split('.', 1)[1]}"
        if rest == "ffn.0" and suffix:
            return f"blocks.{block_idx}.ffn.net.0.proj{suffix}"
        if rest in ("ffn.0.weight", "ffn.0.bias") and not suffix:
            return f"blocks.{block_idx}.ffn.net.0.proj.{rest.split('.', 2)[2]}"
        if rest == "ffn.2" and suffix:
            return f"blocks.{block_idx}.ffn.net.2{suffix}"
        if rest in ("ffn.2.weight", "ffn.2.bias") and not suffix:
            return f"blocks.{block_idx}.ffn.net.2.{rest.split('.', 2)[2]}"

    raise FP8CheckpointError(f"Unrecognized Comfy Wan 2.2 tensor key: {key}{suffix}")


def read_safetensors_header(path: Path) -> dict[str, Any]:
    """Read only the JSON header of a local .safetensors file without mapping tensor weights."""
    if path.suffix.lower() != ".safetensors":
        raise FP8CheckpointError(f"Expected .safetensors file, got: {path.name}")
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise FP8CheckpointError(f"Truncated safetensors file: {path.name}")
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len == 0 or header_len > 64 * 1024 * 1024:
            raise FP8CheckpointError(f"Invalid safetensors header length {header_len}: {path.name}")
        raw_header = fh.read(header_len)
        if len(raw_header) != header_len:
            raise FP8CheckpointError(f"Truncated safetensors header: {path.name}")
    try:
        return json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FP8CheckpointError(f"Corrupt safetensors JSON header in {path.name}: {exc}") from exc


def inspect_comfy_fp8_header(
    path: Path,
    *,
    num_blocks: int = 40,
    require_full_wan22: bool = True,
) -> ComfyFP8HeaderSummary:
    """Validate a Comfy-Org scaled FP8 safetensors header before loading any weight payload."""
    header = read_safetensors_header(path)
    metadata = header.pop("__metadata__", None)
    dtype_counts: dict[str, int] = {}
    fp8_weights: set[str] = set()
    scale_weights: set[str] = set()
    scale_inputs: set[str] = set()
    has_marker = False

    for key, info in header.items():
        dtype = info.get("dtype")
        shape = info.get("shape")
        dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
        if key == "scaled_fp8":
            if dtype != "F8_E4M3":
                raise FP8CheckpointError(f"Unsupported scaled_fp8 marker dtype: {dtype}")
            has_marker = True
            continue
        mapped = comfy_to_diffusers_key(key, num_blocks=num_blocks)
        assert mapped is not None
        if mapped.endswith(".scale_weight"):
            if dtype not in ("F32", "BF16", "F16"):
                raise FP8CheckpointError(f"Invalid scale_weight dtype {dtype} on {key}")
            if len(shape) not in (0, 1, 2):
                raise FP8CheckpointError(f"Unsupported scale_weight rank {shape} on {key}")
            scale_weights.add(mapped[: -len(".scale_weight")])
        elif mapped.endswith(".scale_input"):
            if dtype not in ("F32", "BF16", "F16"):
                raise FP8CheckpointError(f"Invalid scale_input dtype {dtype} on {key}")
            scale_inputs.add(mapped[: -len(".scale_input")])
        elif dtype in ("F8_E4M3", "F8_E5M2"):
            if not mapped.endswith(".weight"):
                raise FP8CheckpointError(f"Unexpected non-weight FP8 tensor: {key}")
            fp8_weights.add(mapped[: -len(".weight")])

    if not has_marker:
        raise FP8CheckpointError("Missing required 'scaled_fp8' marker; refusing unverified FP8 checkpoint")
    if not fp8_weights:
        raise FP8CheckpointError("Checkpoint contains zero FP8 weight tensors")
    missing_scales = fp8_weights - scale_weights
    if missing_scales:
        sample = sorted(missing_scales)[:5]
        raise FP8CheckpointError(
            f"Unscaled FP8 weights detected (missing scale_weight for {len(missing_scales)} layers, e.g. {sample})"
        )
    orphan_scales = scale_weights - fp8_weights
    if orphan_scales:
        raise FP8CheckpointError(f"Orphan scale_weight tensors without FP8 weights: {sorted(orphan_scales)[:5]}")

    if require_full_wan22:
        if len(header) != COMFY_SCALED_FP8_TENSOR_COUNT:
            raise FP8CheckpointError(
                f"Expected {COMFY_SCALED_FP8_TENSOR_COUNT} tensors in Wan 2.2 FP8 checkpoint, got {len(header)}"
            )
        if len(fp8_weights) != COMFY_SCALED_LINEAR_COUNT:
            raise FP8CheckpointError(
                f"Expected {COMFY_SCALED_LINEAR_COUNT} FP8 linear layers, got {len(fp8_weights)}"
            )

    return ComfyFP8HeaderSummary(
        total_tensors=len(header),
        fp8_weight_count=len(fp8_weights),
        scale_weight_count=len(scale_weights),
        scale_input_count=len(scale_inputs),
        has_scaled_fp8_marker=has_marker,
        dtype_counts=dtype_counts,
        metadata=metadata,
    )


def validate_comfy_fp8_state_dict(
    state_dict: dict[str, torch.Tensor],
    *,
    num_blocks: int = 40,
    require_marker: bool = True,
) -> dict[str, Any]:
    """Validate an in-memory Comfy scaled FP8 state_dict and convert keys to Diffusers layout."""
    has_marker = "scaled_fp8" in state_dict
    if require_marker and not has_marker:
        raise FP8CheckpointError("Missing 'scaled_fp8' marker tensor; refusing naive/unscaled FP8 checkpoint")

    base_tensors: dict[str, torch.Tensor] = {}
    weight_scales: dict[str, torch.Tensor] = {}
    input_scales: dict[str, torch.Tensor] = {}
    fp8_modules: set[str] = set()

    for key, tensor in state_dict.items():
        if key == "scaled_fp8":
            if tensor.dtype != torch.float8_e4m3fn:
                raise FP8CheckpointError(f"Unsupported scaled_fp8 marker dtype: {tensor.dtype}")
            continue
        mapped = comfy_to_diffusers_key(key, num_blocks=num_blocks)
        assert mapped is not None
        if mapped.endswith(".scale_weight"):
            prefix = mapped[: -len(".scale_weight")]
            scale = tensor.detach().to(torch.float32)
            if not torch.isfinite(scale).all() or not (scale > 0).all():
                raise FP8CheckpointError(f"Invalid non-finite or non-positive scale_weight on {key}")
            weight_scales[prefix] = scale
        elif mapped.endswith(".scale_input"):
            prefix = mapped[: -len(".scale_input")]
            scale = tensor.detach().to(torch.float32)
            if not torch.isfinite(scale).all() or not (scale > 0).all():
                raise FP8CheckpointError(f"Invalid non-finite or non-positive scale_input on {key}")
            input_scales[prefix] = scale
        else:
            if mapped in base_tensors:
                raise FP8CheckpointError(f"Duplicate mapped Diffusers tensor key: {mapped}")
            if tensor.dtype == torch.float8_e4m3fn:
                if not mapped.endswith(".weight"):
                    raise FP8CheckpointError(f"FP8 tensor found on non-weight key: {key}")
                if not torch.isfinite(tensor.to(torch.float32)).all():
                    raise FP8CheckpointError(f"Non-finite FP8 weight values on {key}")
                fp8_modules.add(mapped[: -len(".weight")])
            elif tensor.dtype == torch.float8_e5m2:
                raise FP8CheckpointError(f"Unsupported FP8 E5M2 weight dtype on {key}; expected float8_e4m3fn")
            elif not torch.isfinite(tensor.float()).all():
                raise FP8CheckpointError(f"Non-finite values in tensor {key}")
            base_tensors[mapped] = tensor

    if not fp8_modules:
        raise FP8CheckpointError("No float8_e4m3fn weight tensors found in Comfy FP8 state_dict")
    missing_scales = fp8_modules - set(weight_scales.keys())
    if missing_scales:
        raise FP8CheckpointError(
            f"Missing scale_weight for FP8 modules ({len(missing_scales)}): {sorted(missing_scales)[:5]}"
        )
    orphan_scales = set(weight_scales.keys()) - fp8_modules
    if orphan_scales:
        raise FP8CheckpointError(
            f"Orphan scale_weight without FP8 weight ({len(orphan_scales)}): {sorted(orphan_scales)[:5]}"
        )
    orphan_input_scales = set(input_scales.keys()) - fp8_modules
    if orphan_input_scales:
        raise FP8CheckpointError(
            f"Orphan scale_input without FP8 weight ({len(orphan_input_scales)}): {sorted(orphan_input_scales)[:5]}"
        )

    all_ones = bool(input_scales) and all(
        torch.allclose(s, torch.ones_like(s)) for s in input_scales.values()
    )
    return {
        "base_tensors": base_tensors,
        "weight_scales": weight_scales,
        "input_scales": input_scales,
        "input_scales_calibrated": bool(input_scales) and not all_ones,
        "fp8_modules": sorted(fp8_modules),
    }


def _set_submodule(root: nn.Module, dotted_name: str, replacement: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root.get_submodule(".".join(parts[:-1])) if len(parts) > 1 else root
    setattr(parent, parts[-1], replacement)


def load_comfy_fp8_into_diffusers(
    model: nn.Module,
    state_dict: dict[str, torch.Tensor],
    *,
    num_blocks: int = 40,
    compute_dtype: torch.dtype = torch.bfloat16,
    execution_mode: ComputeExecutionMode = ComputeExecutionMode.FP8_NATIVE_TENSORWISE,
    restore_sensitive_to_bf16: bool = True,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Load a validated Comfy-Org scaled FP8 state_dict into a Diffusers WanTransformer3DModel."""
    converted = validate_comfy_fp8_state_dict(state_dict, num_blocks=num_blocks, require_marker=True)
    base_tensors: dict[str, torch.Tensor] = converted["base_tensors"]
    weight_scales: dict[str, torch.Tensor] = converted["weight_scales"]
    input_scales: dict[str, torch.Tensor] = converted["input_scales"]
    fp8_modules: list[str] = converted["fp8_modules"]

    target_device = torch.device(device) if device is not None else None
    restored_sensitive: list[str] = []
    installed_fp8: list[str] = []
    standard_state: dict[str, torch.Tensor] = {}

    consumed_keys: set[str] = set()
    for mod_name in fp8_modules:
        w_key = f"{mod_name}.weight"
        b_key = f"{mod_name}.bias"
        w_fp8 = base_tensors[w_key]
        w_scale = weight_scales[mod_name]
        bias = base_tensors.get(b_key)
        try:
            module = model.get_submodule(mod_name)
        except AttributeError as exc:
            raise FP8CheckpointError(f"Mapped FP8 layer not found on target model: {mod_name}") from exc
        if not isinstance(module, nn.Linear):
            raise FP8CheckpointError(f"Expected nn.Linear at {mod_name}, got {type(module).__name__}")
        expected_shape = (module.out_features, module.in_features)
        if tuple(w_fp8.shape) != expected_shape:
            raise FP8CheckpointError(
                f"Weight shape mismatch on {mod_name}: expected {expected_shape}, got {tuple(w_fp8.shape)}"
            )
        if bias is not None and (bias.ndim != 1 or bias.shape[0] != module.out_features):
            raise FP8CheckpointError(
                f"Bias shape mismatch on {mod_name}: expected ({module.out_features},), got {tuple(bias.shape)}"
            )
        consumed_keys.add(w_key)
        if b_key in base_tensors:
            consumed_keys.add(b_key)

        if restore_sensitive_to_bf16 and mod_name in SENSITIVE_DIFFUSERS_MODULES:
            dequant = (w_fp8.to(torch.float32) * w_scale.to(torch.float32)).to(compute_dtype)
            if not torch.isfinite(dequant).all():
                raise FP8CheckpointError(f"Non-finite dequantized weight on sensitive layer {mod_name}")
            standard_state[w_key] = dequant
            if bias is not None:
                standard_state[b_key] = bias.to(compute_dtype)
            restored_sensitive.append(mod_name)
            continue

        granularity = FP8Granularity.PER_TENSOR if w_scale.numel() == 1 else FP8Granularity.PER_ROW
        try:
            validate_granularity_and_mode(granularity, execution_mode)
        except ValueError as exc:
            raise FP8CheckpointError(str(exc)) from exc

        static_in = None
        if converted["input_scales_calibrated"] and mod_name in input_scales:
            s_in = input_scales[mod_name]
            if granularity != FP8Granularity.PER_TENSOR or s_in.numel() != 1:
                raise FP8CheckpointError(
                    f"Calibrated static scale_input on {mod_name} is unsupported for granularity={granularity.value}"
                )
            static_in = s_in

        fp8_layer = ScaledFP8Linear.from_quantized(
            weight_fp8=w_fp8,
            weight_scale=w_scale,
            bias=bias.to(compute_dtype) if bias is not None else None,
            granularity=granularity,
            compute_dtype=compute_dtype,
            execution_mode=execution_mode,
            static_input_scale=static_in,
            layer_name=mod_name,
        )
        if target_device is not None:
            fp8_layer = fp8_layer.to(target_device)
        _set_submodule(model, mod_name, fp8_layer)
        installed_fp8.append(mod_name)

    for key, tensor in base_tensors.items():
        if key in consumed_keys:
            continue
        standard_state[key] = tensor.to(compute_dtype)

    expected_non_fp8 = {
        name: param for name, param in model.named_parameters()
        if not any(name.startswith(prefix + ".") for prefix in installed_fp8)
    }
    missing_non_fp8 = set(expected_non_fp8.keys()) - set(standard_state.keys())
    extra_non_fp8 = set(standard_state.keys()) - set(expected_non_fp8.keys())
    if missing_non_fp8 or extra_non_fp8:
        raise FP8CheckpointError(
            f"State dict key mismatch after Comfy FP8 conversion: "
            f"missing={sorted(missing_non_fp8)[:5]}, extra={sorted(extra_non_fp8)[:5]}"
        )
    for k, param in expected_non_fp8.items():
        if tuple(standard_state[k].shape) != tuple(param.shape):
            raise FP8CheckpointError(
                f"Tensor shape mismatch on {k}: expected {tuple(param.shape)}, got {tuple(standard_state[k].shape)}"
            )

    incompatible = model.load_state_dict(standard_state, strict=False)
    bad_missing = [
        k for k in incompatible.missing_keys
        if not any(k.startswith(prefix + ".") for prefix in installed_fp8)
    ]
    if bad_missing or incompatible.unexpected_keys:
        raise FP8CheckpointError(
            f"Incomplete model load: bad_missing={bad_missing[:5]}, unexpected={incompatible.unexpected_keys[:5]}"
        )
    if target_device is not None:
        model.to(target_device)

    return {
        "source_format": "comfy_scaled_fp8_legacy",
        "quantized_layer_count": len(installed_fp8),
        "quantized_layer_names": sorted(installed_fp8),
        "installed_fp8_layers": len(installed_fp8),
        "restored_sensitive_bf16_layers": sorted(restored_sensitive),
        "input_scales_calibrated": converted["input_scales_calibrated"],
        "activation_scaling_policy": (
            "static_calibrated" if converted["input_scales_calibrated"] else "dynamic_runtime_amax"
        ),
        "requested_compute_mode": execution_mode.value,
        "execution_mode_requested": execution_mode.value,
    }

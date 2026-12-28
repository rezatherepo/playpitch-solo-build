"""LightX2V V1 speed-adapter validation, non-mutating pre-merge, and cached runtime hooks.

Preserves the exact verified 400-layer mapping per Wan 2.2 expert from
`lightx2v/Wan2.2-Lightning/Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1`.

Two clean execution paths:
  1. `merge_lightx2v_into_model_copy`: Fuses `W' = W + strength * (alpha/rank) * (up @ down)`
     in FP32 onto an isolated copy BEFORE FP8 quantization, eliminating 400 Python hooks and
     800 extra matmuls per denoising step while leaving the original BF16 baseline untouched.
  2. `apply_lora_hooks` + `LightX2VAdapterCache`: Caches validated LoRA tensors in memory
     (avoiding P2's 1.23 GB disk reload per render) and attaches/removes hooks safely for
     unmerged Comfy FP8 or BF16 baseline comparisons.

Both paths enforce double-application guards (`LoRADoubleApplicationError`).
"""

from __future__ import annotations

from contextlib import contextmanager
import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fp8_linear import ScaledFP8Linear

LIGHTX2V_EXPECTED_LAYER_COUNT = 400
LIGHTX2V_EXPECTED_TENSOR_COUNT = 1200
LIGHTX2V_EXPECTED_RANK = 64
_LORA_STATE_ATTR = "_playpitch_lora_state"


class LoRAValidationError(ValueError):
    """Raised when LightX2V adapter keys, rank, dimensions, or values are invalid."""


class LoRADoubleApplicationError(RuntimeError):
    """Raised if an adapter would be merged or hooked onto an already-adapted model."""


def lightx2v_key_to_diffusers(src_key: str, *, num_blocks: int = 40) -> str:
    """Translate a LightX2V V1 Wan key to its exact Diffusers WanTransformer3DModel submodule path."""
    parts = src_key.split(".")
    if len(parts) != 5:
        raise LoRAValidationError(f"Unexpected LightX2V key format: {src_key!r}")
    prefix, blocks, idx_str, section, leaf = parts
    if prefix != "diffusion_model" or blocks != "blocks" or not idx_str.isdigit():
        raise LoRAValidationError(f"Unexpected LightX2V key prefix: {src_key!r}")
    idx = int(idx_str)
    if not (0 <= idx < num_blocks):
        raise LoRAValidationError(f"LightX2V block index out of range [0, {num_blocks}): {src_key!r}")
    if section == "ffn":
        if leaf not in ("0", "2"):
            raise LoRAValidationError(f"Unexpected LightX2V FFN leaf: {src_key!r}")
        target = "ffn.net.0.proj" if leaf == "0" else "ffn.net.2"
    elif section in ("self_attn", "cross_attn"):
        attn = "attn1" if section == "self_attn" else "attn2"
        proj_map = {"q": "to_q", "k": "to_k", "v": "to_v", "o": "to_out.0"}
        if leaf not in proj_map:
            raise LoRAValidationError(f"Unexpected LightX2V attention leaf: {src_key!r}")
        target = f"{attn}.{proj_map[leaf]}"
    else:
        raise LoRAValidationError(f"Unexpected LightX2V section: {src_key!r}")
    return f"blocks.{idx}.{target}"


@dataclass(frozen=True)
class LoRALayerEntry:
    source_key: str
    diffusers_module: str
    down: torch.Tensor
    up: torch.Tensor
    alpha: float
    rank: int

    @property
    def base_scale(self) -> float:
        return self.alpha / float(self.rank)


def parse_lightx2v_state_dict(
    state_dict: dict[str, torch.Tensor],
    *,
    num_blocks: int = 40,
    expected_layer_count: int = LIGHTX2V_EXPECTED_LAYER_COUNT,
    expected_rank: int = LIGHTX2V_EXPECTED_RANK,
    strict_count: bool = True,
) -> list[LoRALayerEntry]:
    """Validate a LightX2V V1 safetensors state_dict and produce typed layer entries."""
    alpha_keys = sorted(k for k in state_dict if k.endswith(".alpha"))
    if strict_count:
        if len(alpha_keys) != expected_layer_count or len(state_dict) != expected_layer_count * 3:
            raise LoRAValidationError(
                f"Expected {expected_layer_count} layers / {expected_layer_count * 3} tensors, "
                f"got {len(alpha_keys)} layers / {len(state_dict)} tensors"
            )
    elif not alpha_keys:
        raise LoRAValidationError("LightX2V state_dict has zero .alpha keys")

    entries: list[LoRALayerEntry] = []
    seen_targets: set[str] = set()
    for a_key in alpha_keys:
        base = a_key[: -len(".alpha")]
        down_key = f"{base}.lora_down.weight"
        up_key = f"{base}.lora_up.weight"
        if down_key not in state_dict or up_key not in state_dict:
            raise LoRAValidationError(f"Incomplete LightX2V triad for {base}")
        down = state_dict[down_key]
        up = state_dict[up_key]
        alpha_t = state_dict[a_key]
        if down.ndim != 2 or up.ndim != 2:
            raise LoRAValidationError(f"LoRA weights must be 2D on {base}")
        rank = int(down.size(0))
        if up.size(1) != rank:
            raise LoRAValidationError(f"LoRA rank mismatch on {base}: down={down.shape}, up={up.shape}")
        if strict_count and rank != expected_rank:
            raise LoRAValidationError(f"Expected LightX2V rank {expected_rank} on {base}, got {rank}")
        alpha = float(alpha_t.item())
        if not torch.isfinite(down.float()).all() or not torch.isfinite(up.float()).all():
            raise LoRAValidationError(f"Non-finite LoRA tensors on {base}")
        target = lightx2v_key_to_diffusers(base, num_blocks=num_blocks)
        if target in seen_targets:
            raise LoRAValidationError(f"Duplicate LightX2V target mapping: {target}")
        seen_targets.add(target)
        entries.append(
            LoRALayerEntry(
                source_key=base,
                diffusers_module=target,
                down=down.detach().contiguous(),
                up=up.detach().contiguous(),
                alpha=alpha,
                rank=rank,
            )
        )
    return entries


def get_model_lora_state(model: nn.Module) -> dict[str, Any] | None:
    return getattr(model, _LORA_STATE_ATTR, None)


def _linear_weight_shape(module: nn.Module) -> tuple[int, int]:
    if isinstance(module, ScaledFP8Linear):
        return (module.out_features, module.in_features)
    if isinstance(module, nn.Linear):
        return (module.out_features, module.in_features)
    raise LoRAValidationError(f"LoRA target is not Linear/ScaledFP8Linear: {type(module).__name__}")


def merge_lightx2v_into_model_copy(
    base_model: nn.Module,
    entries: list[LoRALayerEntry],
    *,
    part: str,
    strength: float = 1.0,
    adapter_sha256: str = "unverified_in_memory",
    in_place: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Merge LightX2V V1 weights into a BF16/FP32 model BEFORE FP8 quantization.

    By default (`in_place=False`), deep-copies `base_model` so the baseline model is NEVER mutated.
    Rejects double application and refuses to merge directly onto an already-FP8-quantized layer.
    """
    existing = get_model_lora_state(base_model)
    if existing is not None:
        raise LoRADoubleApplicationError(
            f"Refusing to merge LightX2V ({part}) onto model with active LoRA state: {existing}"
        )
    if strength < 0:
        raise LoRAValidationError(f"Negative LoRA strength is disallowed: {strength}")

    target_model = base_model if in_place else copy.deepcopy(base_model)
    merged_count = 0

    with torch.inference_mode():
        for entry in entries:
            mod = target_model.get_submodule(entry.diffusers_module)
            if isinstance(mod, ScaledFP8Linear):
                raise LoRAValidationError(
                    f"Cannot directly merge LoRA into already-quantized FP8 layer {entry.diffusers_module}; "
                    "merge into BF16 before FP8 quantization or use runtime hooks."
                )
            if not isinstance(mod, nn.Linear):
                raise LoRAValidationError(
                    f"Expected nn.Linear at {entry.diffusers_module}, got {type(mod).__name__}"
                )
            expected_shape = (mod.out_features, mod.in_features)
            actual_shape = (entry.up.size(0), entry.down.size(1))
            if actual_shape != expected_shape:
                raise LoRAValidationError(
                    f"Adapter dimension mismatch on {entry.diffusers_module}: "
                    f"expected {expected_shape}, got {actual_shape}"
                )
            scale = float(strength) * entry.base_scale
            if scale != 0.0:
                w_dev = mod.weight.device
                w_dtype = mod.weight.dtype
                up_f = entry.up.to(device=w_dev, dtype=torch.float32)
                down_f = entry.down.to(device=w_dev, dtype=torch.float32)
                updated = mod.weight.detach().to(torch.float32) + scale * (up_f @ down_f)
                if not torch.isfinite(updated).all():
                    raise LoRAValidationError(f"Non-finite weight after LoRA merge on {entry.diffusers_module}")
                mod.weight.copy_(updated.to(w_dtype))
            merged_count += 1

    state_meta = {
        "mode": "merged",
        "part": part,
        "strength": float(strength),
        "layer_count": merged_count,
        "adapter_sha256": adapter_sha256,
    }
    setattr(target_model, _LORA_STATE_ATTR, state_meta)
    return target_model, state_meta


@contextmanager
def apply_lora_hooks(
    model: nn.Module,
    entries: list[LoRALayerEntry],
    *,
    part: str,
    strength: float = 1.0,
    enabled: bool = True,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.bfloat16,
    adapter_sha256: str = "unverified_in_memory",
) -> Iterator[dict[str, Any]]:
    """Temporarily install LightX2V residual forward hooks without mutating weights.

    Prevents accidental double application if weights are already merged or hooked.
    Works identically on both BF16 `nn.Linear` and `ScaledFP8Linear` modules.
    """
    if not enabled or strength == 0.0:
        yield {"mode": "disabled", "part": part, "hook_count": 0}
        return

    existing = get_model_lora_state(model)
    if existing is not None:
        raise LoRADoubleApplicationError(
            f"Refusing to attach LightX2V hooks ({part}) on model with existing LoRA state: {existing}"
        )

    hooks = []
    target_device = torch.device(device) if device is not None else None
    try:
        for entry in entries:
            mod = model.get_submodule(entry.diffusers_module)
            expected_shape = _linear_weight_shape(mod)
            actual_shape = (entry.up.size(0), entry.down.size(1))
            if actual_shape != expected_shape:
                raise LoRAValidationError(
                    f"Adapter dimension mismatch on {entry.diffusers_module}: "
                    f"expected {expected_shape}, got {actual_shape}"
                )
            mod_dev = target_device
            if mod_dev is None:
                if isinstance(mod, ScaledFP8Linear):
                    mod_dev = mod.weight_fp8.device
                else:
                    mod_dev = mod.weight.device
            down = entry.down.to(device=mod_dev, dtype=dtype)
            up = entry.up.to(device=mod_dev, dtype=dtype)
            scale = float(strength) * entry.base_scale

            def _make_hook(d: torch.Tensor, u: torch.Tensor, s: float):
                def _hook(_module, inputs, output):
                    x = inputs[0].to(dtype=d.dtype)
                    delta = F.linear(F.linear(x, d), u)
                    return output + delta.to(dtype=output.dtype) * s
                return _hook

            hooks.append(mod.register_forward_hook(_make_hook(down, up, scale)))

        state_meta = {
            "mode": "hooks",
            "part": part,
            "strength": float(strength),
            "hook_count": len(hooks),
            "adapter_sha256": adapter_sha256,
        }
        setattr(model, _LORA_STATE_ATTR, state_meta)
        yield state_meta
    finally:
        for handle in hooks:
            handle.remove()
        if getattr(model, _LORA_STATE_ATTR, None) is not None and getattr(model, _LORA_STATE_ATTR).get("mode") == "hooks":
            delattr(model, _LORA_STATE_ATTR)


class LightX2VAdapterCache:
    """In-memory cache for verified LightX2V V1 safetensors so warm renders never touch disk."""

    def __init__(self) -> None:
        self._cache: dict[tuple[str, str], tuple[list[LoRALayerEntry], str]] = {}

    def load(
        self,
        part: str,
        safetensors_path: Path,
        *,
        expected_sha256: str | None = None,
        strict_count: bool = True,
    ) -> tuple[list[LoRALayerEntry], str]:
        from safetensors.torch import load_file
        from .manifests import sha256_file

        resolved = str(safetensors_path.resolve())
        key = (part, resolved)
        if key in self._cache:
            return self._cache[key]

        digest = sha256_file(safetensors_path)
        if expected_sha256 and digest.lower() != expected_sha256.lower():
            raise LoRAValidationError(
                f"LightX2V adapter SHA-256 mismatch for {safetensors_path.name}: "
                f"expected {expected_sha256}, got {digest}"
            )
        state = load_file(resolved, device="cpu")
        entries = parse_lightx2v_state_dict(state, strict_count=strict_count)
        self._cache[key] = (entries, digest)
        return entries, digest

    def clear(self) -> None:
        self._cache.clear()

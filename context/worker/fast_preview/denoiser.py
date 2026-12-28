"""Optimized Wan 2.2 Euler flow denoising loop with explicit SDPA backend & LoRA fidelity.

Preserves exact Priority 2 flow-matching Euler math, expert split boundaries, and
CFG=1.0 / CFG>1.0 semantics while minimizing synchronization, redundant allocations,
and dtype thrashing.

Priority 3A.1 guarantees:
  - Enforces merged LoRA strength fidelity: refuses to run if requested `lora_strength`
    diverges from the permanently merged strength on an expert.
  - Distinguishes requested attention policy from observed kernel (`unknown_uninstrumented_sdpa`
    whenever multiple CUDA SDPA kernels are eligible and no profiler trace confirmed dispatch).
  - Never mutates caller-provided `latents` in place so OOM retries remain 100% deterministic.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from enum import Enum
import time
from typing import Any, Callable, Iterator

import torch
import torch.nn as nn

from .lora import LoRALayerEntry, apply_lora_hooks, get_model_lora_state
from .profiles import FastPreviewProfile, build_sigma_schedule
from .residency import ModelResidencyManager


class AttentionBackend(str, Enum):
    AUTO = "auto"
    FLASH_OR_MEM_EFFICIENT = "flash_or_mem_efficient"
    FLASH = "flash"
    MEM_EFFICIENT = "mem_efficient"
    CUDNN = "cudnn"
    MATH = "math"


@dataclass
class StepTimingRecord:
    step_index: int  # 1-based step index matching Priority 2 steps.csv
    expert: str
    sigma: float
    next_sigma: float
    step_s: float
    gpu_ms: float | None
    conditioning_variant: str


@contextmanager
def sdpa_backend_context(
    backend: AttentionBackend,
    device: torch.device,
) -> Iterator[tuple[str, str]]:
    """Configure PyTorch 2.8 SDPA kernels safely.

    Yields `(configured_policy, observed_kernel)` where `observed_kernel` is `"unknown_uninstrumented_sdpa"`
    whenever multiple CUDA kernels are eligible without profiler-level dispatch confirmation.
    """
    if device.type != "cuda" or not torch.cuda.is_available():
        yield "cpu_sdpa", "cpu_sdpa"
        return

    from torch.nn.attention import SDPBackend, sdpa_kernel

    if backend == AttentionBackend.AUTO:
        backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH]
        policy = "cuda_sdpa_auto(flash|efficient|cudnn|math)"
        observed = "unknown_uninstrumented_sdpa"
    elif backend == AttentionBackend.FLASH_OR_MEM_EFFICIENT:
        backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
        policy = "cuda_sdpa(flash|efficient)"
        observed = "unknown_uninstrumented_sdpa"
    elif backend == AttentionBackend.FLASH:
        backends = [SDPBackend.FLASH_ATTENTION]
        policy = "cuda_sdpa(flash)"
        observed = "enforced_flash_attention"
    elif backend == AttentionBackend.MEM_EFFICIENT:
        backends = [SDPBackend.EFFICIENT_ATTENTION]
        policy = "cuda_sdpa(efficient)"
        observed = "enforced_mem_efficient_attention"
    elif backend == AttentionBackend.CUDNN:
        backends = [SDPBackend.CUDNN_ATTENTION]
        policy = "cuda_sdpa(cudnn)"
        observed = "enforced_cudnn_attention"
    elif backend == AttentionBackend.MATH:
        backends = [SDPBackend.MATH]
        policy = "cuda_sdpa(math)"
        observed = "enforced_math_attention"
    else:
        raise ValueError(f"Unsupported AttentionBackend: {backend!r}")

    with sdpa_kernel(backends):
        yield policy, observed


def maybe_compile_expert(model: nn.Module, compile_mode: str = "none") -> tuple[nn.Module, dict[str, Any]]:
    """Opt-in torch.compile wrapper. Disabled ('none') by default until Phase 3B measures cold/warm impact."""
    if compile_mode == "none" or not compile_mode:
        return model, {"compiled": False, "compile_mode": "none"}
    if compile_mode not in ("default", "reduce-overhead", "max-autotune-no-cudagraphs"):
        raise ValueError(f"Unsupported compile_mode: {compile_mode!r}")
    compiled = torch.compile(model, mode=compile_mode)
    return compiled, {"compiled": True, "compile_mode": compile_mode}


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


@torch.inference_mode()
def run_denoising(
    *,
    residency: ModelResidencyManager,
    profile: FastPreviewProfile,
    latents: torch.Tensor,
    condition_fn: Callable[[int, str], tuple[torch.Tensor, str]],
    positive_embeds: torch.Tensor,
    negative_embeds: torch.Tensor | None = None,
    lora_entries_by_part: dict[str, list[LoRALayerEntry]] | None = None,
    lora_hashes_by_part: dict[str, str] | None = None,
    lora_strength: float = 1.0,
    attention_backend: AttentionBackend = AttentionBackend.FLASH_OR_MEM_EFFICIENT,
    compute_dtype: torch.dtype = torch.bfloat16,
    synchronize_steps: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run two-expert Euler flow denoising over `profile` and return denoised FP32 latents + telemetry."""
    device = residency.device
    sigmas = build_sigma_schedule(profile)
    # Clone so OOM retries reuse the exact unmodified initial noise tensor deterministically
    z = latents.to(device=device, dtype=torch.float32).clone()
    pos_emb = positive_embeds.to(device=device, dtype=compute_dtype)
    neg_emb = (
        negative_embeds.to(device=device, dtype=compute_dtype)
        if (profile.cfg > 1.0 and negative_embeds is not None)
        else None
    )
    if profile.cfg > 1.0 and neg_emb is None:
        raise ValueError(f"Profile {profile.name!r} uses cfg={profile.cfg} > 1.0 but negative_embeds is None")

    step_records: list[StepTimingRecord] = []
    expert_denoise_s = {"high": 0.0, "low": 0.0}
    expert_lora_modes: dict[str, str] = {}
    expert_lora_strength_effective: dict[str, float] = {}
    expert_lora_hashes_observed: dict[str, str] = {}
    use_cuda_events = synchronize_steps and device.type == "cuda" and torch.cuda.is_available()

    t_tensors = [
        torch.tensor([sigmas[i] * 1000.0], device=device, dtype=torch.float32)
        for i in range(profile.steps)
    ]

    with sdpa_backend_context(attention_backend, device) as (configured_policy, observed_kernel):
        for part, start_step, end_step in (("high", 0, profile.split), ("low", profile.split, profile.steps)):
            if start_step >= end_step:
                continue
            with residency.acquire_expert(part) as model:
                model_lora_state = get_model_lora_state(model)
                already_merged = bool(model_lora_state and model_lora_state.get("mode") == "merged")
                need_runtime_hooks = profile.lightning and not already_merged

                if profile.lightning and already_merged:
                    merged_strength = float(model_lora_state.get("strength", 1.0))
                    if abs(float(lora_strength) - merged_strength) > 1e-6:
                        raise ValueError(
                            f"Requested lora_strength={lora_strength} conflicts with permanently merged "
                            f"expert ({part}) strength={merged_strength}; cannot execute mismatched strength"
                        )
                    expert_lora_modes[part] = "pre_merged"
                    expert_lora_strength_effective[part] = merged_strength
                    if model_lora_state.get("adapter_sha256"):
                        expert_lora_hashes_observed[part] = str(model_lora_state["adapter_sha256"])
                    hook_ctx = nullcontext({"mode": "pre_merged", "strength": merged_strength})
                elif need_runtime_hooks:
                    entries = (lora_entries_by_part or {}).get(part)
                    if not entries:
                        raise ValueError(
                            f"Profile {profile.name!r} requires LightX2V ({part}) but expert is not pre-merged "
                            "and no runtime adapter entries were supplied."
                        )
                    adapter_sha = (lora_hashes_by_part or {}).get(part, "unknown")
                    expert_lora_modes[part] = "runtime_hooks" if lora_strength > 0.0 else "runtime_hooks_zero_strength"
                    expert_lora_strength_effective[part] = float(lora_strength)
                    if adapter_sha != "unknown":
                        expert_lora_hashes_observed[part] = adapter_sha
                    hook_ctx = apply_lora_hooks(
                        model,
                        entries,
                        part=part,
                        strength=float(lora_strength),
                        enabled=(float(lora_strength) > 0.0),
                        device=device,
                        dtype=compute_dtype,
                        adapter_sha256=adapter_sha,
                    )
                else:
                    if already_merged:
                        raise ValueError(
                            f"Profile {profile.name!r} has lightning=False, but loaded expert ({part}) "
                            "has LightX2V LoRA permanently merged. Use an unmerged expert."
                        )
                    expert_lora_modes[part] = "none"
                    expert_lora_strength_effective[part] = 0.0
                    hook_ctx = nullcontext({"mode": "none", "strength": 0.0})

                with hook_ctx:
                    if synchronize_steps:
                        _sync_device(device)
                    part_start = time.perf_counter()

                    for i in range(start_step, end_step):
                        cond_tensor, cond_variant = condition_fn(i, part)
                        cond_dev = cond_tensor.to(device=device, dtype=compute_dtype, non_blocking=True)

                        if use_cuda_events:
                            ev_start = torch.cuda.Event(enable_timing=True)
                            ev_end = torch.cuda.Event(enable_timing=True)
                            ev_start.record()
                        elif synchronize_steps:
                            _sync_device(device)
                        step_t0 = time.perf_counter()

                        model_input = torch.cat([z.to(compute_dtype), cond_dev], dim=1)
                        t_step = t_tensors[i]

                        velocity = model(
                            hidden_states=model_input,
                            timestep=t_step,
                            encoder_hidden_states=pos_emb,
                            return_dict=False,
                        )[0].float()

                        if profile.cfg > 1.0:
                            uncond = model(
                                hidden_states=model_input,
                                timestep=t_step,
                                encoder_hidden_states=neg_emb,
                                return_dict=False,
                            )[0].float()
                            velocity = uncond + profile.cfg * (velocity - uncond)

                        dt_sigma = sigmas[i + 1] - sigmas[i]
                        z = z + dt_sigma * velocity

                        if not torch.isfinite(z).all():
                            raise ValueError(f"Non-finite latent after step {i + 1} ({part})")

                        gpu_ms: float | None = None
                        if use_cuda_events:
                            ev_end.record()
                            torch.cuda.synchronize(device)
                            gpu_ms = float(ev_start.elapsed_time(ev_end))
                        elif synchronize_steps:
                            _sync_device(device)
                        step_elapsed = time.perf_counter() - step_t0

                        step_records.append(
                            StepTimingRecord(
                                step_index=i + 1,
                                expert=part,
                                sigma=float(sigmas[i]),
                                next_sigma=float(sigmas[i + 1]),
                                step_s=step_elapsed,
                                gpu_ms=gpu_ms,
                                conditioning_variant=cond_variant,
                            )
                        )

                    if synchronize_steps:
                        _sync_device(device)
                    expert_denoise_s[part] = time.perf_counter() - part_start

    return z, {
        "sigma_schedule": sigmas,
        "attention_backend_requested": attention_backend.value,
        "effective_attention_backend": configured_policy,
        "attention_kernel_observed": observed_kernel,
        "expert_lora_modes": expert_lora_modes,
        "lora_strength_requested": float(lora_strength) if profile.lightning else 0.0,
        "lora_strength_effective": expert_lora_strength_effective,
        "lora_hashes_observed": expert_lora_hashes_observed,
        "high_denoise_s": expert_denoise_s["high"],
        "low_denoise_s": expert_denoise_s["low"],
        "total_denoise_s": expert_denoise_s["high"] + expert_denoise_s["low"],
        "steps": [
            {
                "step": r.step_index,
                "expert": r.expert,
                "sigma": r.sigma,
                "next_sigma": r.next_sigma,
                "step_s": r.step_s,
                "gpu_ms": r.gpu_ms,
                "conditioning_variant": r.conditioning_variant,
            }
            for r in step_records
        ],
    }

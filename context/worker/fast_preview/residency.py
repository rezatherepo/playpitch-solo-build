"""GPU model residency, memory budgeting, normalized device locking, and stage-aware OOM recovery.

Priority 3A.1 guarantees:
  - Normalized device locks: `cuda` and `cuda:0` always resolve to the exact same physical lock.
  - Explicit transient memory admission for CUDA TorchAO quantization, FP32 scratch, VAE decode
    intermediates, and resident RIFE allocations.
  - Prevents loading a complete unquantized BF16 second expert onto CUDA while the first
    resident expert occupies required conversion workspace, unless memory admission permits it.
  - Bounded stage-aware OOM recovery covering:
      expert_load / expert_warmup, prompt_encoding, reference_conditioning / vae_encode,
      denoising, vae_decode (with guaranteed retry after enabling tiling), and rife_finishing.
  - Never retries indefinitely; records every downgrade explicitly in `fallback_history`.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from enum import Enum
import gc
import threading
import time
from typing import Any, Callable, Iterator

import torch
import torch.nn as nn

GIB = 1024 ** 3


class ExecutionMode(str, Enum):
    BF16_SEQUENTIAL = "bf16_sequential"
    FP8_SEQUENTIAL = "fp8_sequential"
    FP8_DUAL_RESIDENT = "fp8_dual_resident"
    AUTO = "auto"


def canonical_device_key(device: torch.device | str) -> str:
    """Normalize device identifiers so `'cuda'` and `'cuda:0'` map to the exact same physical key."""
    dev = torch.device(device)
    if dev.type == "cuda":
        idx = dev.index
        if idx is None:
            idx = int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
        return f"cuda:{idx}"
    return dev.type


@dataclass(frozen=True)
class MemoryBudget:
    """Explicit component memory footprints for residency & conversion admission (bytes).

    Derived from Wan 2.2 14B parameter counts (400 block linears = 14.05B params, ~248M
    sensitive BF16 params) and Priority 1/2 L40S peak allocation measurements.
    """

    fp8_expert_bytes: int = int(13.55 * GIB)
    bf16_expert_bytes: int = int(26.65 * GIB)
    # Transient peak workspace during in-place CUDA TorchAO FP8 quantization of one 14B expert
    torchao_quant_transient_bytes: int = int(14.50 * GIB)
    lora_unmerged_per_expert_bytes: int = int(0.62 * GIB)
    vae_fp32_bytes: int = int(0.48 * GIB)
    vae_bf16_bytes: int = int(0.24 * GIB)
    vae_decode_workspace_bytes: int = int(2.80 * GIB)
    rife_weights_bytes: int = int(0.08 * GIB)
    rife_workspace_bytes: int = int(0.95 * GIB)
    fp32_scratch_bytes: int = int(1.25 * GIB)
    # Denoising activations + FP32 scratch + VAE/RIFE workspace + allocator headroom
    activation_headroom_bytes: int = int(9.50 * GIB)

    def estimate_required_bytes(
        self,
        mode: ExecutionMode,
        *,
        lora_merged: bool = True,
        vae_precision: str = "fp32",
        rife_resident: bool = True,
    ) -> int:
        vae_b = self.vae_bf16_bytes if vae_precision == "bf16" else self.vae_fp32_bytes
        rife_b = (self.rife_weights_bytes + self.rife_workspace_bytes) if rife_resident else 0
        lora_b = 0 if lora_merged else self.lora_unmerged_per_expert_bytes
        headroom = max(
            self.activation_headroom_bytes,
            self.fp32_scratch_bytes + self.vae_decode_workspace_bytes + int(4.50 * GIB),
        )
        if mode == ExecutionMode.FP8_DUAL_RESIDENT:
            return 2 * self.fp8_expert_bytes + lora_b + vae_b + rife_b + headroom
        if mode == ExecutionMode.FP8_SEQUENTIAL:
            return self.fp8_expert_bytes + lora_b + vae_b + rife_b + headroom
        if mode == ExecutionMode.BF16_SEQUENTIAL:
            return self.bf16_expert_bytes + lora_b + vae_b + rife_b + headroom
        raise ValueError(f"Cannot estimate raw bytes for unresolved mode: {mode}")

    def estimate_cuda_quantization_peak_bytes(
        self,
        *,
        already_resident_fp8_experts: int = 0,
        vae_precision: str = "fp32",
        rife_resident: bool = True,
    ) -> int:
        """Peak VRAM needed to quantize one BF16 expert on CUDA (e.g. TorchAO) alongside resident modules."""
        vae_b = self.vae_bf16_bytes if vae_precision == "bf16" else self.vae_fp32_bytes
        rife_b = self.rife_weights_bytes if rife_resident else 0
        return (
            already_resident_fp8_experts * self.fp8_expert_bytes
            + self.bf16_expert_bytes
            + self.torchao_quant_transient_bytes
            + vae_b
            + rife_b
        )

    def can_admit_cuda_quantization(
        self,
        available_vram_bytes: int,
        *,
        already_resident_fp8_experts: int = 0,
        vae_precision: str = "fp32",
        rife_resident: bool = True,
    ) -> tuple[bool, int]:
        """Return `(admitted, required_bytes)` for quantizing an expert on CUDA without OOM."""
        required = self.estimate_cuda_quantization_peak_bytes(
            already_resident_fp8_experts=already_resident_fp8_experts,
            vae_precision=vae_precision,
            rife_resident=rife_resident,
        )
        return (available_vram_bytes >= required), required

    def select_mode(
        self,
        *,
        available_vram_bytes: int,
        requested_mode: ExecutionMode = ExecutionMode.AUTO,
        lora_merged: bool = True,
        vae_precision: str = "fp32",
        rife_resident: bool = True,
    ) -> tuple[ExecutionMode, str, dict[str, Any]]:
        """Choose the safest supported residency mode from real GPU VRAM availability."""
        estimates = {
            m.value: self.estimate_required_bytes(
                m, lora_merged=lora_merged, vae_precision=vae_precision, rife_resident=rife_resident
            )
            for m in (
                ExecutionMode.FP8_DUAL_RESIDENT,
                ExecutionMode.FP8_SEQUENTIAL,
                ExecutionMode.BF16_SEQUENTIAL,
            )
        }
        quant_peak_0 = self.estimate_cuda_quantization_peak_bytes(
            already_resident_fp8_experts=0, vae_precision=vae_precision, rife_resident=rife_resident
        )
        quant_peak_1 = self.estimate_cuda_quantization_peak_bytes(
            already_resident_fp8_experts=1, vae_precision=vae_precision, rife_resident=rife_resident
        )
        breakdown = {
            "available_vram_bytes": available_vram_bytes,
            "available_vram_gib": round(available_vram_bytes / GIB, 3),
            "estimated_required_bytes": estimates,
            "estimated_required_gib": {k: round(v / GIB, 3) for k, v in estimates.items()},
            "cuda_quant_peak_0_resident_gib": round(quant_peak_0 / GIB, 3),
            "cuda_quant_peak_1_resident_gib": round(quant_peak_1 / GIB, 3),
            "lora_merged": lora_merged,
            "vae_precision": vae_precision,
            "rife_resident": rife_resident,
        }
        if available_vram_bytes <= 0:
            fallback = (
                ExecutionMode.BF16_SEQUENTIAL
                if requested_mode == ExecutionMode.BF16_SEQUENTIAL
                else ExecutionMode.FP8_SEQUENTIAL
            )
            return fallback, "no_cuda_vram_detected_using_sequential", breakdown

        if requested_mode == ExecutionMode.AUTO:
            if available_vram_bytes >= estimates[ExecutionMode.FP8_DUAL_RESIDENT.value]:
                return ExecutionMode.FP8_DUAL_RESIDENT, "auto_selected_dual_resident_fits_budget", breakdown
            if available_vram_bytes >= estimates[ExecutionMode.FP8_SEQUENTIAL.value]:
                return ExecutionMode.FP8_SEQUENTIAL, "auto_selected_fp8_sequential_vram_constrained", breakdown
            return ExecutionMode.FP8_SEQUENTIAL, "auto_low_vram_fp8_sequential_with_oom_guard", breakdown

        if requested_mode == ExecutionMode.FP8_DUAL_RESIDENT:
            if available_vram_bytes >= estimates[ExecutionMode.FP8_DUAL_RESIDENT.value]:
                return ExecutionMode.FP8_DUAL_RESIDENT, "explicit_dual_resident_verified", breakdown
            return (
                ExecutionMode.FP8_SEQUENTIAL,
                "downgraded_requested_dual_resident_insufficient_vram",
                breakdown,
            )

        return requested_mode, f"explicit_{requested_mode.value}", breakdown


@dataclass
class FallbackEvent:
    timestamp_utc: float
    stage: str
    reason: str
    from_mode: str
    to_mode: str
    detail: str = ""


def query_device_vram(device: torch.device) -> tuple[int, int]:
    """Return (free_bytes, total_bytes) for CUDA devices, or (0, 0) on CPU."""
    if device.type == "cuda" and torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info(device)
        return int(free_b), int(total_b)
    return 0, 0


def gpu_memory_snapshot(device: torch.device) -> dict[str, int]:
    if device.type == "cuda" and torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info(device)
        return {
            "total_bytes": int(total_b),
            "free_bytes": int(free_b),
            "allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "reserved_bytes": int(torch.cuda.memory_reserved(device)),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        }
    return {
        "total_bytes": 0,
        "free_bytes": 0,
        "allocated_bytes": 0,
        "reserved_bytes": 0,
        "peak_allocated_bytes": 0,
        "peak_reserved_bytes": 0,
    }


_GLOBAL_DEVICE_LOCKS_GUARD = threading.Lock()
_GLOBAL_DEVICE_LOCKS: dict[str, threading.RLock] = {}


def get_device_lock(device: torch.device | str) -> threading.RLock:
    """Return the normalized per-physical-device reentrant lock (`cuda` == `cuda:0`)."""
    key = canonical_device_key(device)
    with _GLOBAL_DEVICE_LOCKS_GUARD:
        lock = _GLOBAL_DEVICE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _GLOBAL_DEVICE_LOCKS[key] = lock
        return lock


class ModelResidencyManager:
    """Manages lazy expert loading, GPU residency, normalized locking, and bounded OOM recovery.

    Invariants:
      - `cuda` and `cuda:0` always share the same physical device lock.
      - Never creates duplicate BF16 + quantized copies of the same expert on GPU.
      - Temporarily offloads resident expert 1 before CUDA TorchAO quantization of expert 2
        when VRAM admission does not cover both simultaneously.
      - Never calls model.to("cpu") or torch.cuda.empty_cache() inside warm dual-resident renders.
      - Bounded stage-aware OOM recovery across all pipeline stages; never retries indefinitely.
    """

    def __init__(
        self,
        *,
        device: torch.device | str = "cuda",
        requested_mode: ExecutionMode = ExecutionMode.AUTO,
        budget: MemoryBudget | None = None,
        lora_merged: bool = True,
        vae_precision: str = "fp32",
        rife_resident: bool = True,
        available_vram_override_bytes: int | None = None,
        max_oom_recoveries: int = 6,
    ) -> None:
        self.device = torch.device(device)
        self.device_key = canonical_device_key(self.device)
        self.requested_mode = requested_mode
        self.budget = budget or MemoryBudget()
        self.lora_merged = lora_merged
        self.vae_precision = vae_precision
        self.rife_resident = rife_resident
        self.available_vram_override_bytes = available_vram_override_bytes
        self.max_oom_recoveries = int(max_oom_recoveries)
        self._device_lock = get_device_lock(self.device)

        avail_bytes = self._current_available_vram_bytes()
        self.active_mode, self.selection_reason, self.budget_breakdown = self.budget.select_mode(
            available_vram_bytes=avail_bytes,
            requested_mode=requested_mode,
            lora_merged=lora_merged,
            vae_precision=vae_precision,
            rife_resident=rife_resident,
        )

        self._experts: dict[str, nn.Module] = {}
        self._expert_device: dict[str, str] = {}
        self._expert_meta: dict[str, dict[str, Any]] = {}
        self._loaders: dict[str, Callable[[], tuple[nn.Module, dict[str, Any]]]] = {}
        self._vae_tiling_forced: bool = False
        self._prompt_encode_forced_cpu: bool = False
        self._rife_batch_forced_one: bool = False
        self._shutdown_called: bool = False

        self.oom_count: int = 0
        self.request_oom_count: int = 0
        self.fallback_history: list[FallbackEvent] = []
        self.request_fallback_history: list[FallbackEvent] = []
        self.transfer_stats: dict[str, float] = {
            "high_to_gpu_s": 0.0,
            "high_to_cpu_s": 0.0,
            "low_to_gpu_s": 0.0,
            "low_to_cpu_s": 0.0,
        }
        self.cumulative_transfer_stats: dict[str, float] = {
            "high_to_gpu_s": 0.0,
            "high_to_cpu_s": 0.0,
            "low_to_gpu_s": 0.0,
            "low_to_cpu_s": 0.0,
        }
        self.load_counts: dict[str, int] = {"high": 0, "low": 0}
        self.load_times_s: dict[str, float] = {}
        self.warmup_move_times_s: dict[str, float] = {}
        self.empty_cache_calls: int = 0

        if self.active_mode != requested_mode and requested_mode != ExecutionMode.AUTO:
            self.record_fallback(
                stage="init",
                reason=self.selection_reason,
                from_mode=requested_mode.value,
                to_mode=self.active_mode.value,
            )

    def _current_available_vram_bytes(self) -> int:
        if self.available_vram_override_bytes is not None:
            return int(self.available_vram_override_bytes)
        free_b, total_b = query_device_vram(self.device)
        return min(free_b, total_b) if total_b > 0 else 0

    @property
    def vae_tiling_forced(self) -> bool:
        return self._vae_tiling_forced

    @property
    def prompt_encode_forced_cpu(self) -> bool:
        return self._prompt_encode_forced_cpu

    @property
    def rife_batch_forced_one(self) -> bool:
        return self._rife_batch_forced_one

    def register_expert_loader(
        self,
        part: str,
        loader: Callable[[], tuple[nn.Module, dict[str, Any]]],
    ) -> None:
        if part not in ("high", "low"):
            raise ValueError(f"Expected expert part 'high' or 'low', got {part!r}")
        self._loaders[part] = loader

    def record_fallback(self, *, stage: str, reason: str, from_mode: str, to_mode: str, detail: str = "") -> None:
        ev = FallbackEvent(
            timestamp_utc=time.time(),
            stage=stage,
            reason=reason,
            from_mode=from_mode,
            to_mode=to_mode,
            detail=detail,
        )
        self.fallback_history.append(ev)
        self.request_fallback_history.append(ev)

    def _add_transfer(self, key: str, seconds: float) -> None:
        self.transfer_stats[key] = self.transfer_stats.get(key, 0.0) + seconds
        self.cumulative_transfer_stats[key] = self.cumulative_transfer_stats.get(key, 0.0) + seconds

    def _sync(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    def _clear_cuda_cache(self) -> None:
        gc.collect()
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.empty_cache_calls += 1

    def begin_request_counters(self) -> None:
        """Reset per-request OOM, fallback, and transfer counters without wiping cumulative process totals."""
        self.request_oom_count = 0
        self.request_fallback_history = []
        for k in self.transfer_stats:
            self.transfer_stats[k] = 0.0

    def reset_render_transfer_stats(self) -> None:
        for k in self.transfer_stats:
            self.transfer_stats[k] = 0.0

    @contextmanager
    def device_session(self) -> Iterator[None]:
        """Serialize GPU execution per normalized physical device so requests never thrash VRAM."""
        if self._shutdown_called:
            raise RuntimeError("ModelResidencyManager has been shut down")
        with self._device_lock:
            yield

    def _resident_gpu_experts(self) -> list[str]:
        return [
            p
            for p, d in self._expert_device.items()
            if canonical_device_key(d) == self.device_key and self.device.type == "cuda"
        ]

    def offload_all_experts_to_cpu(self) -> list[str]:
        """Move any GPU-resident experts back to CPU and clear CUDA cache."""
        offloaded: list[str] = []
        for part in list(self._experts.keys()):
            if canonical_device_key(self._expert_device.get(part, "cpu")) == self.device_key and self.device.type == "cuda":
                dt = self._move_expert(part, torch.device("cpu"))
                self._add_transfer(f"{part}_to_cpu_s", dt)
                offloaded.append(part)
        if offloaded:
            self._clear_cuda_cache()
        return offloaded

    def prepare_for_cuda_quantization(self, target_part: str) -> dict[str, Any]:
        """Ensure sufficient CUDA VRAM headroom before loading an unquantized BF16 expert for TorchAO conversion.

        If another expert is currently resident on CUDA and memory admission cannot fit both the
        resident FP8 expert AND the transient BF16 quantization workspace simultaneously, temporarily
        offloads the resident expert to CPU first.
        """
        resident_others = [p for p in self._resident_gpu_experts() if p != target_part]
        avail_bytes = self._current_available_vram_bytes()
        admitted, required = self.budget.can_admit_cuda_quantization(
            avail_bytes,
            already_resident_fp8_experts=len(resident_others),
            vae_precision=self.vae_precision,
            rife_resident=self.rife_resident,
        )
        offloaded: list[str] = []
        if resident_others and not admitted:
            for p in resident_others:
                dt = self._move_expert(p, torch.device("cpu"))
                self._add_transfer(f"{p}_to_cpu_s", dt)
                offloaded.append(p)
            self._clear_cuda_cache()
            self.record_fallback(
                stage="cuda_quantization_admission",
                reason="temporary_offload_before_second_expert_cuda_quantization",
                from_mode=self.active_mode.value,
                to_mode=self.active_mode.value,
                detail=f"offloaded={offloaded}; required_gib={required / GIB:.2f}; avail_gib={avail_bytes / GIB:.2f}",
            )
        return {
            "target_part": target_part,
            "admitted_without_offload": admitted,
            "required_bytes": required,
            "available_bytes": avail_bytes,
            "temporarily_offloaded": offloaded,
        }

    def _ensure_loaded(self, part: str) -> nn.Module:
        if part in self._experts:
            return self._experts[part]
        if part not in self._loaders:
            raise RuntimeError(f"No loader registered for expert {part!r}")
        t0 = time.perf_counter()
        try:
            model, meta = self._loaders[part]()
            model.eval().requires_grad_(False)
        except BaseException:
            # Guarantee no half-loaded expert remains cached after loader failure/OOM
            self._experts.pop(part, None)
            self._expert_meta.pop(part, None)
            self._expert_device.pop(part, None)
            self._clear_cuda_cache()
            raise
        self._experts[part] = model
        self._expert_meta[part] = meta
        self._expert_device[part] = canonical_device_key(self._detect_module_device(model))
        self.load_counts[part] = self.load_counts.get(part, 0) + 1
        self.load_times_s[part] = time.perf_counter() - t0
        return model

    @staticmethod
    def _detect_module_device(model: nn.Module) -> torch.device:
        for p in model.parameters():
            return p.device
        for b in model.buffers():
            return b.device
        return torch.device("cpu")

    def _move_expert(self, part: str, target: torch.device) -> float:
        model = self._experts[part]
        target_key = canonical_device_key(target)
        current = self._expert_device.get(part, "cpu")
        if current == target_key:
            return 0.0
        self._sync()
        t0 = time.perf_counter()
        try:
            model.to(target)
            self._sync()
        except BaseException:
            # Partial device movement safety: NEVER leave tensors split across CPU/GPU or stale metadata!
            try:
                model.to("cpu")
                self._sync()
                self._expert_device[part] = "cpu"
            except BaseException:
                # If rollback to CPU itself fails, evict the unusable cached expert completely
                self._experts.pop(part, None)
                self._expert_meta.pop(part, None)
                self._expert_device.pop(part, None)
            self._clear_cuda_cache()
            raise
        elapsed = time.perf_counter() - t0
        self._expert_device[part] = target_key
        return elapsed

    def warmup_residents(self) -> dict[str, Any]:
        """Pre-load experts according to active residency mode with bounded OOM recovery."""
        with self.device_session():
            for part in ("high", "low"):
                if part not in self._loaders:
                    continue
                for _attempt in range(2):
                    try:
                        self._ensure_loaded(part)
                        if self.active_mode == ExecutionMode.FP8_DUAL_RESIDENT:
                            dt = self._move_expert(part, self.device)
                            self.warmup_move_times_s[part] = self.warmup_move_times_s.get(part, 0.0) + dt
                        else:
                            dt = self._move_expert(part, torch.device("cpu"))
                            self.warmup_move_times_s[part] = self.warmup_move_times_s.get(part, 0.0) + dt
                        break
                    except Exception as exc:
                        if not _is_oom_exception(exc):
                            raise
                        recovery = self.handle_oom("expert_warmup", exc)
                        if not recovery["retry"]:
                            raise

            # If expert 1 was temporarily offloaded during expert 2 CUDA quantization, restore it
            if self.active_mode == ExecutionMode.FP8_DUAL_RESIDENT:
                for part in ("high", "low"):
                    if part in self._experts and self._expert_device.get(part) != self.device_key:
                        try:
                            dt = self._move_expert(part, self.device)
                            self.warmup_move_times_s[part] = self.warmup_move_times_s.get(part, 0.0) + dt
                        except Exception as exc:
                            if not _is_oom_exception(exc):
                                raise
                            recovery = self.handle_oom("expert_warmup", exc)
                            if not recovery["retry"]:
                                raise
                            break

            return {
                "active_mode": self.active_mode.value,
                "load_times_s": dict(self.load_times_s),
                "warmup_move_times_s": dict(self.warmup_move_times_s),
                "expert_devices": dict(self._expert_device),
                "memory": gpu_memory_snapshot(self.device),
            }

    @contextmanager
    def acquire_expert(self, part: str) -> Iterator[nn.Module]:
        """Make `part` available on `self.device` with mode-appropriate residency handling."""
        if part not in ("high", "low"):
            raise ValueError(f"Unsupported expert part: {part!r}")
        other = "low" if part == "high" else "high"
        model = self._ensure_loaded(part)

        if self.active_mode == ExecutionMode.FP8_DUAL_RESIDENT:
            if self._expert_device.get(part) != self.device_key:
                dt = self._move_expert(part, self.device)
                self._add_transfer(f"{part}_to_gpu_s", dt)
            yield model
            return

        # Sequential modes (FP8_SEQUENTIAL or BF16_SEQUENTIAL): offload peer before moving target
        if other in self._experts and self._expert_device.get(other) == self.device_key:
            dt_off = self._move_expert(other, torch.device("cpu"))
            self._add_transfer(f"{other}_to_cpu_s", dt_off)
            self._clear_cuda_cache()

        if self._expert_device.get(part) != self.device_key:
            dt_on = self._move_expert(part, self.device)
            self._add_transfer(f"{part}_to_gpu_s", dt_on)

        try:
            yield model
        finally:
            if self.active_mode != ExecutionMode.FP8_DUAL_RESIDENT and part in self._experts:
                dt_off = self._move_expert(part, torch.device("cpu"))
                self._add_transfer(f"{part}_to_cpu_s", dt_off)
                self._clear_cuda_cache()

    def handle_oom(
        self,
        stage: str,
        exc: BaseException,
        *,
        current_rife_batch_size: int | None = None,
    ) -> dict[str, Any]:
        """Bounded stage-aware OOM recovery ladder covering all 7 execution stages.

        Never retries indefinitely: enforces stage transitions plus `max_oom_recoveries` cap.
        """
        self.oom_count += 1
        self.request_oom_count += 1
        prev_mode = self.active_mode
        detail = f"{type(exc).__name__}: {str(exc)[:220]}"

        if self.oom_count > self.max_oom_recoveries:
            self.offload_all_experts_to_cpu()
            self._clear_cuda_cache()
            self.record_fallback(
                stage=stage,
                reason="cuda_oom_max_recovery_budget_exceeded",
                from_mode=prev_mode.value,
                to_mode="failed",
                detail=detail,
            )
            return {
                "retry": False,
                "action": "abort_oom_exhausted",
                "active_mode": self.active_mode.value,
                "oom_count": self.oom_count,
            }

        # Stage: prompt_encoding -> fall back text encoder to CPU once
        if stage == "prompt_encoding":
            if not self._prompt_encode_forced_cpu:
                self._prompt_encode_forced_cpu = True
                self._clear_cuda_cache()
                self.record_fallback(
                    stage=stage,
                    reason="cuda_oom_fallback_prompt_encoder_to_cpu",
                    from_mode=prev_mode.value,
                    to_mode=f"{self.active_mode.value}+cpu_text_encoder",
                    detail=detail,
                )
                return {
                    "retry": True,
                    "action": "fallback_prompt_encoder_cpu",
                    "active_mode": self.active_mode.value,
                    "oom_count": self.oom_count,
                }
            # Already on CPU; cannot recover further
            self._clear_cuda_cache()
            self.record_fallback(
                stage=stage,
                reason="cuda_oom_recovery_exhausted",
                from_mode=prev_mode.value,
                to_mode="failed",
                detail=detail,
            )
            return {
                "retry": False,
                "action": "abort_oom_exhausted",
                "active_mode": self.active_mode.value,
                "oom_count": self.oom_count,
            }

        # Stage: rife_finishing -> offload any resident experts + drop RIFE batch size to 1 once
        if stage == "rife_finishing":
            had_gpu_experts = bool(self._resident_gpu_experts())
            can_shrink_rife = (
                not self._rife_batch_forced_one
                and (current_rife_batch_size is None or current_rife_batch_size > 1)
            )
            if self.active_mode == ExecutionMode.FP8_DUAL_RESIDENT or had_gpu_experts or can_shrink_rife:
                self.offload_all_experts_to_cpu()
                if self.active_mode == ExecutionMode.FP8_DUAL_RESIDENT:
                    self.active_mode = ExecutionMode.FP8_SEQUENTIAL
                self._rife_batch_forced_one = True
                self._clear_cuda_cache()
                self.record_fallback(
                    stage=stage,
                    reason="cuda_oom_rife_offload_and_batch1",
                    from_mode=prev_mode.value,
                    to_mode=f"{self.active_mode.value}+rife_batch_1",
                    detail=detail,
                )
                return {
                    "retry": True,
                    "action": "reduce_rife_batch_to_1",
                    "rife_batch_size": 1,
                    "active_mode": self.active_mode.value,
                    "oom_count": self.oom_count,
                }
            self._clear_cuda_cache()
            self.record_fallback(
                stage=stage,
                reason="cuda_oom_recovery_exhausted",
                from_mode=prev_mode.value,
                to_mode="failed",
                detail=detail,
            )
            return {
                "retry": False,
                "action": "abort_oom_exhausted",
                "active_mode": self.active_mode.value,
                "oom_count": self.oom_count,
            }

        # Step 1 for expert_load / expert_warmup / reference_conditioning / vae_encode / denoising / vae_decode:
        # Downgrade FP8_DUAL_RESIDENT -> FP8_SEQUENTIAL and offload all experts
        if self.active_mode == ExecutionMode.FP8_DUAL_RESIDENT:
            self.offload_all_experts_to_cpu()
            self.active_mode = ExecutionMode.FP8_SEQUENTIAL
            self._clear_cuda_cache()
            self.record_fallback(
                stage=stage,
                reason="cuda_oom_recovery",
                from_mode=prev_mode.value,
                to_mode=self.active_mode.value,
                detail=detail,
            )
            return {
                "retry": True,
                "action": "downgrade_to_fp8_sequential",
                "active_mode": self.active_mode.value,
                "oom_count": self.oom_count,
            }

        # Step 2 for VAE stages (vae_encode / vae_decode / reference_conditioning):
        # Offload any resident experts and enable tiled VAE once (guaranteed retry!)
        if stage in ("vae_encode", "vae_decode", "reference_conditioning") and not self._vae_tiling_forced:
            self.offload_all_experts_to_cpu()
            self._vae_tiling_forced = True
            self._clear_cuda_cache()
            self.record_fallback(
                stage=stage,
                reason="cuda_oom_enable_vae_tiling",
                from_mode=prev_mode.value,
                to_mode=f"{self.active_mode.value}+tiled_vae",
                detail=detail,
            )
            return {
                "retry": True,
                "action": "enable_vae_tiling",
                "active_mode": self.active_mode.value,
                "oom_count": self.oom_count,
            }

        # Exhausted safe recovery ladder: abort cleanly
        self.offload_all_experts_to_cpu()
        self._clear_cuda_cache()
        self.record_fallback(
            stage=stage,
            reason="cuda_oom_recovery_exhausted",
            from_mode=prev_mode.value,
            to_mode="failed",
            detail=detail,
        )
        return {
            "retry": False,
            "action": "abort_oom_exhausted",
            "active_mode": self.active_mode.value,
            "oom_count": self.oom_count,
        }

    def expert_metadata(self, part: str) -> dict[str, Any]:
        return dict(self._expert_meta.get(part, {}))

    def status_report(self) -> dict[str, Any]:
        return {
            "device": str(self.device),
            "device_key": self.device_key,
            "requested_mode": self.requested_mode.value,
            "active_mode": self.active_mode.value,
            "selection_reason": self.selection_reason,
            "budget_breakdown": self.budget_breakdown,
            "loaded_experts": sorted(self._experts.keys()),
            "expert_devices": dict(self._expert_device),
            "load_counts": dict(self.load_counts),
            "load_times_s": dict(self.load_times_s),
            "warmup_move_times_s": dict(self.warmup_move_times_s),
            "transfer_stats_s": dict(self.transfer_stats),
            "cumulative_transfer_stats_s": dict(self.cumulative_transfer_stats),
            "vae_tiling_forced": self._vae_tiling_forced,
            "prompt_encode_forced_cpu": self._prompt_encode_forced_cpu,
            "rife_batch_forced_one": self._rife_batch_forced_one,
            "oom_count": self.oom_count,
            "request_oom_count": self.request_oom_count,
            "empty_cache_calls": self.empty_cache_calls,
            "fallback_history": [asdict(ev) for ev in self.fallback_history],
            "request_fallback_history": [asdict(ev) for ev in self.request_fallback_history],
            "memory": gpu_memory_snapshot(self.device),
        }

    def shutdown(self) -> None:
        """Explicitly release all GPU-resident models and clear allocator caches."""
        with self._device_lock:
            for part in list(self._experts.keys()):
                try:
                    self._experts[part].to("cpu")
                except Exception:
                    pass
                self._expert_device[part] = "cpu"
            self._experts.clear()
            self._expert_device.clear()
            self._expert_meta.clear()
            self._loaders.clear()
            self._clear_cuda_cache()
            self._shutdown_called = True


def _is_oom_exception(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg and ("cuda" in msg or "cublas" in msg or "hip" in msg)

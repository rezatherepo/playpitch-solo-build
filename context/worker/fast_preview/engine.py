"""End-to-end Priority 3A.1 fast preview engine coordinating provenance, residency, FP8, VAE, finishing, and QA.

Priority 3A.1 guarantees:
  - Enforces externally pinned model provenance (`verify_official_wan_tree` or one-time verified
    `StagingReceipt`, plus externally trusted `prequantized.manifest.json` digest verification).
  - Protects `initialize()` and `render()` under normalized per-device locks with guaranteed
    cleanup on failure and complete reference release on `shutdown()`.
  - Prevents loading a second BF16 expert onto CUDA during TorchAO quantization when VRAM
    admission does not fit both experts + conversion workspace simultaneously.
  - Bounded stage-aware OOM recovery across all 7 stages (including guaranteed VAE tiling retry
    and RIFE batch-1 retry) with deterministic initial noise preservation.
  - Strict separation of exclusive stage timings vs inclusive totals, accurate cold/first-profile/warm
    classification, zero double-counted setup, full FP8 fallback event capture, and merged LoRA
    strength / hash provenance fidelity.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
import time
import uuid
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn

from .conditioning import PromptEmbeddingCache, prepare_identity_conditioning
from .contract import ContractValidationError, FastPreviewJobSpec, validate_spec_against_engine_config
from .denoiser import AttentionBackend, maybe_compile_expert, run_denoising
from .diagnostics import evaluate_quality_gate, track_delivery_motion_and_detail
from .finisher import FastPreviewFinisher
from .fp8_checkpoint import (
    TRANSFORMER_BLOCK_LINEAR_COUNT,
    inspect_comfy_fp8_header,
    load_comfy_fp8_into_diffusers,
)
from .fp8_linear import (
    ComputeExecutionMode,
    ExpertFP8Inventory,
    FP8Granularity,
    FP8QuantConfig,
    PRODUCTION_WAN22_EXPECTED_QUANTIZED_LAYERS,
    collect_dtype_inventory,
    export_scaled_fp8_safetensors,
    inspect_scaled_fp8_header_and_metadata,
    load_scaled_fp8_safetensors,
    quantize_module_fp8,
    reset_fp8_telemetry,
)
from .lora import LightX2VAdapterCache, get_model_lora_state, merge_lightx2v_into_model_copy
from .manifests import (
    PINNED_OFFICIAL_WAN_LOCK_SHA256,
    ensure_contained_path,
    load_fp8_lock,
    lock_digest,
    official_expert_shard_digests,
    sha256_file,
    verify_comfy_fp8_expert,
    verify_lightx2v_v1_adapter,
    verify_official_wan_tree,
    verify_prequantized_manifest,
    verify_staging_receipt,
)
from .profiles import (
    DEFAULT_FRAMES,
    DEFAULT_HEIGHT,
    DEFAULT_LORA_STRENGTH,
    DEFAULT_SEED,
    DEFAULT_WIDTH,
    FAST_PREVIEW_PROFILES,
    P2_BASELINE_NEGATIVE,
    resolve_prompt,
)
from .residency import (
    ExecutionMode,
    MemoryBudget,
    ModelResidencyManager,
    _is_oom_exception,
    gpu_memory_snapshot,
)
from .telemetry import RunTelemetry, collect_environment_metadata
from .vae import VAEConfig, VAEWrapper


@dataclass(frozen=True)
class EngineConfig:
    weights_dir: Path
    preview_assets_dir: Path
    device: str = "cuda"
    # FP8 source strategy:
    #   "official_diffusers_quantize" | "comfy_fp8_scaled" | "prequantized_safetensors" | "bf16_baseline"
    fp8_source: str = "official_diffusers_quantize"
    fp8_backend: str = "scaled_fp8_linear"  # "scaled_fp8_linear" | "torchao"
    fp8_granularity: FP8Granularity = FP8Granularity.PER_ROW
    fp8_execution_mode: ComputeExecutionMode = ComputeExecutionMode.FP8_NATIVE_ROWWISE
    fp8_use_fast_accum: bool = False
    lora_merge_before_quant: bool = True
    merged_lora_strength: float = DEFAULT_LORA_STRENGTH
    prequantized_manifest: Path | None = None
    prequantized_manifest_sha256: str | None = None
    require_trusted_prequantized_digest: bool = True
    staging_receipt: Path | None = None
    staging_receipt_sha256: str | None = None
    verify_official_weights_on_init: bool = True
    execution_mode: ExecutionMode = ExecutionMode.AUTO
    vae_precision: str = "fp32"
    vae_tiling: str = "auto_on_oom"
    vae_residency: str = "resident"
    attention_backend: AttentionBackend = AttentionBackend.FLASH_OR_MEM_EFFICIENT
    compile_mode: str = "none"
    rife_batch_size: int = 8
    direct_gpu_handoff: bool = True
    compute_rgb_hash: bool = False
    qa_workers: int | None = None
    prompt_cache_max_entries: int = 32
    warmup_on_init: bool = False
    available_vram_override_bytes: int | None = None
    enable_diagnostics: bool = True
    # Production Wan 2.2 enforces 400 eligible block linears per expert; smaller values are
    # permitted ONLY when explicit synthetic `expert_loader_override` is injected in unit tests.
    expected_fp8_layers_per_expert: int = PRODUCTION_WAN22_EXPECTED_QUANTIZED_LAYERS


def _is_cuda_oom(exc: BaseException) -> bool:
    return _is_oom_exception(exc)


def _preprocess_anchor_to_tensor(anchor_rgb: np.ndarray, width: int, height: int) -> torch.Tensor:
    """Resize portrait with Lanczos fit and normalize to [-1, 1] float32 [1, 3, H, W]."""
    img = Image.fromarray(anchor_rgb, mode="RGB")
    fitted = ImageOps.fit(img, (width, height), method=Image.Resampling.LANCZOS)
    arr = np.asarray(fitted, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()


def _resolve_expected_mode_label(fp8_backend: str, fp8_execution_mode: ComputeExecutionMode) -> str:
    if fp8_backend == "torchao":
        if fp8_execution_mode in (ComputeExecutionMode.FP8_WEIGHT_ONLY, ComputeExecutionMode.TORCHAO_WEIGHT_ONLY):
            return ComputeExecutionMode.TORCHAO_WEIGHT_ONLY.value
        if fp8_execution_mode in (
            ComputeExecutionMode.FP8_NATIVE_TENSORWISE,
            ComputeExecutionMode.TORCHAO_DYNAMIC_TENSORWISE,
        ):
            return ComputeExecutionMode.TORCHAO_DYNAMIC_TENSORWISE.value
        return ComputeExecutionMode.TORCHAO_DYNAMIC_ROWWISE.value
    return fp8_execution_mode.value


def evaluate_benchmark_eligibility(
    *,
    fp8_source: str,
    fp8_execution_mode: ComputeExecutionMode,
    fp8_backend: str,
    residency_requested: ExecutionMode,
    residency_actual: ExecutionMode,
    vae_precision_requested: str,
    vae_precision_actual: str,
    qa_decision: str,
    qa_hold_reasons: list[str],
    diagnostics_enabled: bool,
    diagnostics_summary: dict[str, Any],
    motion_rows: list[dict[str, Any]] | None,
    request_oom_count: int,
    process_oom_count_total: int,
    fp8_fallback_events: dict[str, list[dict[str, Any]]],
    dtype_inv: dict[str, Any],
    expert_metadata: dict[str, dict[str, Any]],
    output_sha256: str,
    initial_noise_sha256: str,
    reference_sha256: str,
    per_step_denoise: list[dict[str, Any]],
    expected_step_count: int,
    expected_fp8_layers_per_expert: int = PRODUCTION_WAN22_EXPECTED_QUANTIZED_LAYERS,
    vae_precision_observation: dict[str, Any] | None = None,
    enforce_p2_controls: bool = False,
    expected_reference_sha256: str | None = None,
    seed: int = DEFAULT_SEED,
    profile_name: str = "p4",
) -> tuple[bool, list[str]]:
    """Evaluate strict benchmark validity criteria using canonical typed FP8 & VAE observations.

    Strict native FP8 candidates require:
      - Priority 1 QA PASS + non-static motion + required motion diagnostics
      - Zero OOM recovery (request and process)
      - Exact residency and independently observed VAE precision parity
      - Canonical per-expert FP8 inventory (`schema_version >= 2`) proving exact expected
        converted layer count (400 in production Wan 2.2), matching layer names, all converted
        layers actually executed, requested native compute mode observed with >0 invocations,
        and zero unexpected FP8 kernel fallbacks.
    Intentional controls (`bf16_baseline`, `fp8_sequential`, `fp8_weight_only`) are evaluated
    strictly against their own requested modes and precision without false disqualification.
    """
    reasons: list[str] = []

    # 1. Priority 1 QA Gate
    if qa_decision != "PASS" or bool(qa_hold_reasons):
        reasons.append(f"qa_{qa_decision.lower()}" if qa_decision != "PASS" else "qa_hold_reasons_nonempty")

    # 2. Static / frozen video & required motion evidence
    mot_diag = (diagnostics_summary or {}).get("motion") or {}
    if bool(mot_diag.get("is_static_video_candidate", False)):
        reasons.append("static_or_frozen_video_candidate")
    if diagnostics_enabled:
        if not motion_rows or mot_diag.get("mean_abs_luma_step") is None:
            reasons.append("missing_motion_diagnostics")

    # 3. OOM recovery (either in this request or prior OOM that degraded residency/tiling/RIFE)
    if request_oom_count > 0 or process_oom_count_total > 0:
        reasons.append("oom_recovery_occurred")

    # 4. Requested vs effective residency parity
    if residency_requested != ExecutionMode.AUTO and residency_actual != residency_requested:
        reasons.append(
            f"residency_mode_mismatch(requested={residency_requested.value},actual={residency_actual.value})"
        )

    # 5. Requested vs independently observed VAE precision parity
    if not vae_precision_actual or vae_precision_actual in ("unobserved", "unknown"):
        reasons.append(f"vae_precision_unobserved(actual={vae_precision_actual!r})")
    elif vae_precision_actual != vae_precision_requested:
        reasons.append(
            f"vae_precision_mismatch(requested={vae_precision_requested},actual={vae_precision_actual})"
        )
    if vae_precision_observation is not None:
        obs_eff = vae_precision_observation.get("effective_execution_precision")
        if obs_eff != vae_precision_requested:
            reasons.append(
                f"vae_precision_mismatch(requested={vae_precision_requested},observed={obs_eff})"
            )
        if not vae_precision_observation.get("encode_observed") or not vae_precision_observation.get("decode_observed"):
            reasons.append("vae_precision_incomplete_observation")

    # 6. Canonical FP8 inventory, execution observation & kernel fallback checks
    is_fp8_run = fp8_source != "bf16_baseline"
    expects_native_fp8_mm = is_fp8_run and fp8_execution_mode not in (
        ComputeExecutionMode.FP8_WEIGHT_ONLY,
        ComputeExecutionMode.TORCHAO_WEIGHT_ONLY,
    )
    if is_fp8_run:
        expected_mode_label = _resolve_expected_mode_label(fp8_backend, fp8_execution_mode)
        required_inv_keys = (
            "actual_converted_layer_count",
            "actual_executed_layer_count",
            "observed_compute_modes",
            "observed_mode_invocation_counts",
        )
        for part in ("high", "low"):
            raw_inv = (dtype_inv or {}).get(part)
            inv = raw_inv.to_dict() if isinstance(raw_inv, ExpertFP8Inventory) else raw_inv
            meta = (expert_metadata or {}).get(part) or {}
            if not isinstance(inv, dict) or any(k not in inv for k in required_inv_keys):
                reasons.append(f"missing_or_invalid_fp8_inventory({part})")
                continue

            actual_conv = int(inv["actual_converted_layer_count"])
            scaled_cnt = int(inv.get("scaled_fp8_linear_count", 0))
            ao_cnt = int(inv.get("torchao_converted_layer_count", 0))
            actual_exec = int(inv["actual_executed_layer_count"])
            actual_names = sorted(str(n) for n in (inv.get("actual_converted_layer_names") or []))
            expected_count = int(expected_fp8_layers_per_expert)
            inv_expected_count = inv.get("expected_quantized_layer_count")
            meta_expected_count = meta.get("quantized_layer_count")
            candidate_q = meta.get("candidate_layer_count")
            skipped_ao = meta.get("skipped_candidate_layers") or []

            # Consistency between component subcounts and total converted count
            if actual_conv != (scaled_cnt + ao_cnt):
                reasons.append(
                    f"inconsistent_fp8_inventory_counts({part}:total={actual_conv}!=scaled+ao={scaled_cnt + ao_cnt})"
                )
            if actual_conv == 0:
                reasons.append(f"incomplete_fp8_layer_conversion({part}:zero_fp8_layers)")
            elif actual_conv != expected_count:
                reasons.append(
                    f"incomplete_fp8_layer_conversion({part}:actual={actual_conv}!=expected={expected_count})"
                )
            elif fp8_backend == "torchao" and (skipped_ao or (candidate_q is not None and ao_cnt < int(candidate_q))):
                reasons.append(f"incomplete_fp8_layer_conversion({part}:torchao_partial)")

            if inv_expected_count is not None and int(inv_expected_count) != expected_count:
                reasons.append(
                    f"fp8_expected_count_mismatch({part}:inventory={inv_expected_count}!=required={expected_count})"
                )
            if meta_expected_count is not None and int(meta_expected_count) != expected_count:
                reasons.append(
                    f"fp8_expected_count_mismatch({part}:metadata={meta_expected_count}!=required={expected_count})"
                )

            expected_names = inv.get("expected_quantized_layer_names") or meta.get("quantized_layer_names") or []
            if expected_names:
                exp_names_sorted = sorted(str(n) for n in expected_names)
                if actual_names != exp_names_sorted:
                    reasons.append(f"fp8_layer_names_mismatch({part})")

            # Require ALL converted FP8 layers to have actually executed
            if actual_exec <= 0 or actual_exec != actual_conv:
                reasons.append(
                    f"fp8_layers_unobserved_or_partially_executed({part}:executed={actual_exec}!=converted={actual_conv})"
                )

            # Check observed compute modes, invocation counts & unexpected fallbacks
            observed_modes = list(inv.get("observed_compute_modes") or [])
            mode_counts = {str(k): int(v) for k, v in (inv.get("observed_mode_invocation_counts") or {}).items()}
            inv_fb_events = list(inv.get("unexpected_fallback_events") or inv.get("fp8_fallback_events") or [])
            ext_fb_events = list((fp8_fallback_events or {}).get(part) or [])
            total_fb = len(inv_fb_events) + len(ext_fb_events)
            total_invocations = sum(v for v in mode_counts.values() if v > 0)

            if total_fb > 0:
                reasons.append("unexpected_fp8_kernel_fallback")

            if expects_native_fp8_mm:
                disallowed_modes = {
                    ComputeExecutionMode.FP8_WEIGHT_ONLY.value,
                    ComputeExecutionMode.TORCHAO_WEIGHT_ONLY.value,
                    ComputeExecutionMode.BF16_BASELINE.value,
                }
                if any(m in disallowed_modes for m in observed_modes):
                    reasons.append("unexpected_fp8_kernel_fallback")
                if (
                    total_invocations <= 0
                    or mode_counts.get(expected_mode_label, 0) <= 0
                    or any(m != expected_mode_label for m in observed_modes)
                ):
                    reasons.append(
                        f"native_fp8_execution_unobserved({part}:requested={expected_mode_label},observed={observed_modes})"
                    )
            else:
                # Intentional weight-only control: must genuinely observe weight-only execution
                if total_invocations <= 0 or mode_counts.get(expected_mode_label, 0) <= 0:
                    reasons.append(
                        f"weight_only_fp8_execution_unobserved({part}:requested={expected_mode_label},observed={observed_modes})"
                    )

    # 7. Required telemetry completeness
    if (
        not output_sha256
        or len(output_sha256) != 64
        or not initial_noise_sha256
        or len(initial_noise_sha256) != 64
        or not reference_sha256
        or len(per_step_denoise) != expected_step_count
    ):
        reasons.append("missing_required_telemetry")

    # 8. Reference portrait, seed & profile controls when enforced by benchmark suite
    if enforce_p2_controls:
        if expected_reference_sha256 and reference_sha256.lower() != expected_reference_sha256.lower():
            reasons.append("invalid_benchmark_control_reference_sha256")
        if seed != DEFAULT_SEED:
            reasons.append(f"invalid_benchmark_control_seed({seed}!={DEFAULT_SEED})")
        if profile_name not in FAST_PREVIEW_PROFILES:
            reasons.append(f"invalid_benchmark_control_profile({profile_name})")

    deduped = list(dict.fromkeys(reasons))
    return (len(deduped) == 0), deduped


class FastPreviewEngine:
    """Reusable resident fast-preview generation and finishing engine."""

    def __init__(
        self,
        config: EngineConfig,
        *,
        # Optional dependency injection hooks for isolated local tests without downloading weights
        expert_loader_override: Callable[[str], tuple[nn.Module, dict[str, Any]]] | None = None,
        text_encoder_fn_override: Callable[[str, str], torch.Tensor] | None = None,
        vae_override: Any | None = None,
        finisher_override: Any | None = None,
        lora_entries_override: dict[str, tuple[list[Any], str]] | None = None,
    ) -> None:
        construct_t0 = time.perf_counter()
        self.config = config
        self.device = torch.device(config.device)
        self.lock = load_fp8_lock()
        self.lock_sha256 = lock_digest()
        self.model_revision = self.lock["official_diffusers_source"]["revision"]
        self.model_hashes: dict[str, str] = {
            "wan_fp8_lock": self.lock_sha256,
            "official_wan_lock": PINNED_OFFICIAL_WAN_LOCK_SHA256,
        }

        self._expert_loader_override = expert_loader_override
        self._text_encoder_fn_override = text_encoder_fn_override
        self._vae_override = vae_override
        self._finisher_override = finisher_override
        self._lora_entries_override = lora_entries_override

        # Enforce verification & production layer-count invariants inside Engine APIs:
        # Bypasses are permitted ONLY with explicit synthetic dependency injection that cannot load real checkpoints.
        self._is_fully_synthetic = (
            expert_loader_override is not None
            and vae_override is not None
            and text_encoder_fn_override is not None
        )
        if not config.verify_official_weights_on_init and not self._is_fully_synthetic:
            raise ValueError(
                "verify_official_weights_on_init=False is forbidden when real model loaders are active; "
                "permitted only with full synthetic test dependency injection"
            )
        if not config.require_trusted_prequantized_digest and expert_loader_override is None:
            raise ValueError(
                "require_trusted_prequantized_digest=False is forbidden when loading real prequantized checkpoints; "
                "permitted only with synthetic expert_loader_override injection"
            )
        if (
            config.expected_fp8_layers_per_expert != PRODUCTION_WAN22_EXPECTED_QUANTIZED_LAYERS
            and expert_loader_override is None
        ):
            raise ValueError(
                f"Custom expected_fp8_layers_per_expert={config.expected_fp8_layers_per_expert} is permitted only "
                f"for explicit synthetic test fixtures; production Wan 2.2 enforces {PRODUCTION_WAN22_EXPECTED_QUANTIZED_LAYERS}"
            )

        self.prompt_cache = PromptEmbeddingCache(max_entries=config.prompt_cache_max_entries)
        self.lora_cache = LightX2VAdapterCache()

        # Pre-validate prequantized manifest AND safetensors headers/metadata BEFORE expensive
        # pipeline/VAE/RIFE initialization or input downloads!
        self.manifest_verify_s: float = 0.0
        self._verified_prequant_manifest: dict[str, Any] | None = None
        if config.fp8_source == "prequantized_safetensors" and self._expert_loader_override is None:
            if config.prequantized_manifest is None:
                raise ValueError("prequantized_manifest is required for fp8_source='prequantized_safetensors'")
            mv_t0 = time.perf_counter()
            trusted_sha = config.prequantized_manifest_sha256 or os.environ.get("PP_PREQUANTIZED_MANIFEST_SHA256")
            self._verified_prequant_manifest = verify_prequantized_manifest(
                config.prequantized_manifest,
                expected_manifest_sha256=trusted_sha,
                require_trusted_digest=config.require_trusted_prequantized_digest,
            )
            expected_gran = FP8Granularity(self._verified_prequant_manifest["granularity"])
            for part in ("high", "low"):
                ckpt_p = Path(self._verified_prequant_manifest["_resolved_expert_paths"][part])
                inspect_scaled_fp8_header_and_metadata(
                    ckpt_p,
                    execution_mode=config.fp8_execution_mode,
                    expected_part=part,
                    expected_granularity=expected_gran,
                    expected_manifest=self._verified_prequant_manifest,
                )
            self.manifest_verify_s = time.perf_counter() - mv_t0
            self.model_hashes["prequantized_manifest"] = self._verified_prequant_manifest["_manifest_sha256"]

        self._lora_permanently_merged = self._detect_permanently_merged_lora()
        self._merged_lora_strength = self._detect_merged_lora_strength()

        self.residency = ModelResidencyManager(
            device=self.device,
            requested_mode=(
                ExecutionMode.BF16_SEQUENTIAL
                if config.fp8_source == "bf16_baseline"
                else config.execution_mode
            ),
            budget=MemoryBudget(),
            lora_merged=self._lora_permanently_merged,
            vae_precision=config.vae_precision,
            rife_resident=True,
            available_vram_override_bytes=config.available_vram_override_bytes,
        )

        self._pipe: Any = None
        self._vae_wrapper: VAEWrapper | None = None
        self._finisher: Any = None
        self._initialized: bool = False
        self._render_count: int = 0
        self._seen_profiles: set[str] = set()
        self.cold_init_s: float = 0.0
        self.setup_breakdown_s: dict[str, float] = {}
        self.environment = collect_environment_metadata(self.device)
        self._lora_hashes: dict[str, str] = {}
        if self._verified_prequant_manifest and self._verified_prequant_manifest.get("lora_merged"):
            for part in ("high", "low"):
                lh = (self._verified_prequant_manifest.get("lora_hashes") or {}).get(part)
                if lh:
                    self._lora_hashes[part] = str(lh)

        self.cold_construct_s: float = time.perf_counter() - construct_t0
        if config.warmup_on_init:
            self.initialize(warmup_experts=True)

    def _detect_permanently_merged_lora(self) -> bool:
        if self._verified_prequant_manifest is not None:
            return bool(self._verified_prequant_manifest.get("lora_merged", False))
        return (
            self.config.fp8_source in ("official_diffusers_quantize", "prequantized_safetensors")
            and bool(self.config.lora_merge_before_quant)
        )

    def _detect_merged_lora_strength(self) -> float:
        if self._verified_prequant_manifest is not None:
            return float(self._verified_prequant_manifest.get("lora_strength", 0.0))
        return float(self.config.merged_lora_strength) if self._lora_permanently_merged else 0.0

    def validate_job_compatibility(self, spec: FastPreviewJobSpec) -> dict[str, Any]:
        """Validate a parsed job request against this engine's live config BEFORE downloads/GPU work."""
        return validate_spec_against_engine_config(
            spec,
            self.config,
            active_residency_mode=self.residency.active_mode,
            lora_permanently_merged=self._lora_permanently_merged,
            merged_lora_strength=self._merged_lora_strength,
            vae_tiling_forced=self.residency.vae_tiling_forced,
        )

    def _verify_live_provenance(self) -> dict[str, Any]:
        """Verify official Wan 2.2 weights once via staging receipt or full pinned manifest scan."""
        cfg = self.config
        if self._is_fully_synthetic:
            return {"verified": True, "mode": "injected_test_mocks"}
        if not cfg.verify_official_weights_on_init:
            raise RuntimeError(
                "Official weight verification cannot be disabled when real model loaders are active"
            )

        need_transformers = cfg.fp8_source in ("bf16_baseline", "official_diffusers_quantize")
        need_adapters = cfg.fp8_source in ("bf16_baseline", "comfy_fp8_scaled", "official_diffusers_quantize")
        components = ["core_config", "text_encoder", "tokenizer", "vae"]
        if need_transformers:
            components.extend(["transformer", "transformer_2"])
        else:
            # Prequantized & Comfy FP8 load architecture JSONs from transformer/ and transformer_2/
            # without touching the 56 GB BF16 shards -> verify both config.json digests explicitly!
            components.append("transformer_configs")
        if need_adapters:
            components.append("lightx2v_v1")

        receipt_path = cfg.staging_receipt or (
            Path(os.environ["PP_STAGING_RECEIPT"]) if os.environ.get("PP_STAGING_RECEIPT") else None
        )
        receipt_sha = (
            cfg.staging_receipt_sha256
            or os.environ.get("PP_STAGING_RECEIPT_SHA256")
            or os.environ.get("PP_TRUSTED_STAGING_RECEIPT_SHA256")
        )
        verdict = verify_official_wan_tree(
            cfg.weights_dir,
            components=components,
            receipt_path=receipt_path,
            expected_receipt_sha256=receipt_sha,
        )
        if verdict.get("receipt_sha256"):
            self.model_hashes["staging_receipt"] = str(verdict["receipt_sha256"])
        return {"verified": True, **verdict}

    def _build_live_expert_loader(self, part: str) -> Callable[[], tuple[nn.Module, dict[str, Any]]]:
        cfg = self.config
        subdir = "transformer" if part == "high" else "transformer_2"

        def _load() -> tuple[nn.Module, dict[str, Any]]:
            os.environ.update(
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                HF_HUB_DISABLE_TELEMETRY="1",
            )
            from diffusers import WanTransformer3DModel
            from safetensors.torch import load_file

            if cfg.fp8_source == "bf16_baseline":
                model_path = ensure_contained_path(cfg.weights_dir, subdir)
                model = WanTransformer3DModel.from_pretrained(
                    str(model_path),
                    local_files_only=True,
                    torch_dtype=torch.bfloat16,
                    use_safetensors=True,
                    low_cpu_mem_usage=True,
                ).eval().requires_grad_(False)
                model, comp_meta = maybe_compile_expert(model, cfg.compile_mode)
                return model, {
                    "quantization_implementation": "none_bf16_baseline",
                    "quantization_source": "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
                    "lora_merged": False,
                    **comp_meta,
                }

            if cfg.fp8_source == "comfy_fp8_scaled":
                fp8_path, rec = verify_comfy_fp8_expert(cfg.weights_dir, part, lock=self.lock)
                self.model_hashes[f"comfy_fp8_{part}"] = rec["sha256"]
                inspect_comfy_fp8_header(fp8_path, num_blocks=40, require_full_wan22=True)
                cfg_path = ensure_contained_path(cfg.weights_dir, Path(subdir) / "config.json")
                with cfg_path.open("r", encoding="utf-8") as fh:
                    model_cfg = json.load(fh)
                model = WanTransformer3DModel.from_config(model_cfg).to(dtype=torch.bfloat16)
                state = load_file(str(fp8_path), device="cpu")
                exec_mode = (
                    ComputeExecutionMode.FP8_WEIGHT_ONLY
                    if cfg.fp8_execution_mode == ComputeExecutionMode.FP8_WEIGHT_ONLY
                    else ComputeExecutionMode.FP8_NATIVE_TENSORWISE
                )
                meta = load_comfy_fp8_into_diffusers(
                    model,
                    state,
                    num_blocks=40,
                    compute_dtype=torch.bfloat16,
                    execution_mode=exec_mode,
                    restore_sensitive_to_bf16=True,
                    device="cpu",
                )
                del state
                gc.collect()
                model, comp_meta = maybe_compile_expert(model.eval().requires_grad_(False), cfg.compile_mode)
                return model, {
                    "quantization_implementation": f"comfy_scaled_fp8->{exec_mode.value}",
                    "quantization_source": f"Comfy-Org/Wan-2.2@{self.lock['comfy_fp8_experts']['revision'][:12]}",
                    "lora_merged": False,
                    **meta,
                    **comp_meta,
                }

            if cfg.fp8_source == "prequantized_safetensors":
                manifest = self._verified_prequant_manifest
                if manifest is None:
                    raise ValueError("prequantized_manifest was not verified prior to loading")
                entry = manifest["experts"][part]
                ckpt_path = Path(manifest["_resolved_expert_paths"][part])
                self.model_hashes[f"prequant_fp8_{part}"] = entry["sha256"]
                cfg_path = ensure_contained_path(cfg.weights_dir, Path(subdir) / "config.json")
                with cfg_path.open("r", encoding="utf-8") as fh:
                    model_cfg = json.load(fh)
                model = WanTransformer3DModel.from_config(model_cfg).to(dtype=torch.bfloat16)
                expected_gran = FP8Granularity(manifest["granularity"])
                meta = load_scaled_fp8_safetensors(
                    model,
                    ckpt_path,
                    compute_dtype=torch.bfloat16,
                    execution_mode=cfg.fp8_execution_mode,
                    expected_part=part,
                    expected_granularity=expected_gran,
                    expected_manifest=manifest,
                    device="cpu",
                )
                if manifest.get("lora_merged"):
                    l_hash = str((manifest.get("lora_hashes") or {}).get(part, ""))
                    self._lora_hashes[part] = l_hash
                    setattr(
                        model,
                        "_playpitch_lora_state",
                        {
                            "mode": "merged",
                            "part": part,
                            "strength": float(manifest.get("lora_strength", 1.0)),
                            "adapter_sha256": l_hash,
                        },
                    )
                model, comp_meta = maybe_compile_expert(model.eval().requires_grad_(False), cfg.compile_mode)
                return model, {
                    "quantization_implementation": f"prequantized_scaled_fp8->{cfg.fp8_execution_mode.value}",
                    "quantization_source": f"{manifest['source_repo']}@{manifest['source_revision'][:12]}",
                    "lora_merged": bool(manifest.get("lora_merged")),
                    "lora_strength": float(manifest.get("lora_strength", 0.0)),
                    **meta,
                    **comp_meta,
                }

            if cfg.fp8_source == "official_diffusers_quantize":
                model_path = ensure_contained_path(cfg.weights_dir, subdir)
                model = WanTransformer3DModel.from_pretrained(
                    str(model_path),
                    local_files_only=True,
                    torch_dtype=torch.bfloat16,
                    use_safetensors=True,
                    low_cpu_mem_usage=True,
                ).eval().requires_grad_(False)
                lora_merged = False
                if cfg.lora_merge_before_quant:
                    entries, l_sha = self._get_lora_entries(part)
                    self._lora_hashes[part] = l_sha
                    model, _ = merge_lightx2v_into_model_copy(
                        model,
                        entries,
                        part=part,
                        strength=float(cfg.merged_lora_strength),
                        adapter_sha256=l_sha,
                        in_place=True,
                    )
                    lora_merged = True

                q_cfg = FP8QuantConfig(
                    backend=cfg.fp8_backend,
                    granularity=cfg.fp8_granularity,
                    execution_mode=cfg.fp8_execution_mode,
                    compute_dtype=torch.bfloat16,
                    use_fast_accum=cfg.fp8_use_fast_accum,
                )
                if cfg.fp8_backend == "torchao" and self.device.type == "cuda":
                    # Memory admission guard: offload resident peer expert BEFORE putting BF16 expert on CUDA
                    self.residency.prepare_for_cuda_quantization(part)
                    model.to(self.device)
                q_meta = quantize_module_fp8(model, q_cfg)
                if cfg.fp8_backend == "torchao" and self.residency.active_mode != ExecutionMode.FP8_DUAL_RESIDENT:
                    model.to("cpu")
                gc.collect()
                model, comp_meta = maybe_compile_expert(model.eval().requires_grad_(False), cfg.compile_mode)
                return model, {
                    "quantization_implementation": f"{cfg.fp8_backend}:{q_meta['execution_mode_intended']}",
                    "quantization_source": f"Wan-AI/Wan2.2-I2V-A14B-Diffusers@{self.model_revision[:12]}",
                    "lora_merged": lora_merged,
                    "lora_strength": float(cfg.merged_lora_strength) if lora_merged else 0.0,
                    **q_meta,
                    **comp_meta,
                }

            raise ValueError(f"Unsupported fp8_source: {cfg.fp8_source!r}")

        return _load

    def _get_lora_entries(self, part: str) -> tuple[list[Any], str]:
        if self._lora_entries_override is not None and part in self._lora_entries_override:
            entries, sha = self._lora_entries_override[part]
            self._lora_hashes[part] = sha
            return entries, sha
        path, rec = verify_lightx2v_v1_adapter(self.config.weights_dir, part, lock=self.lock)
        self.model_hashes[f"lightx2v_v1_{part}"] = rec["sha256"]
        entries, sha = self.lora_cache.load(part, path, expected_sha256=rec["sha256"], strict_count=True)
        self._lora_hashes[part] = sha
        return entries, sha

    @torch.inference_mode()
    def initialize(self, *, warmup_experts: bool = False) -> dict[str, Any]:
        """Thread-safe one-time setup of provenance checks, text pipeline, VAE, finisher, and expert loaders."""
        with self.residency.device_session():
            if self._initialized:
                if warmup_experts:
                    self.residency.warmup_residents()
                return {
                    "already_initialized": True,
                    "cold_init_s": self.cold_init_s,
                    "setup_breakdown_s": self._exclusive_setup_breakdown(),
                    "residency": self.residency.status_report(),
                }

            t_total = time.perf_counter()
            try:
                # 0. Provenance verification before touching model binaries
                t0 = time.perf_counter()
                provenance_info = self._verify_live_provenance()
                self.setup_breakdown_s["provenance_verify_s"] = time.perf_counter() - t0

                # 1. Pipeline (text encoder + VAE) or injected mocks
                t0 = time.perf_counter()
                if self._vae_override is not None:
                    vae_mod = self._vae_override
                else:
                    os.environ.update(
                        HF_HUB_OFFLINE="1",
                        TRANSFORMERS_OFFLINE="1",
                        HF_HUB_DISABLE_TELEMETRY="1",
                    )
                    from diffusers import WanImageToVideoPipeline

                    self._pipe = WanImageToVideoPipeline.from_pretrained(
                        str(self.config.weights_dir),
                        transformer=None,
                        transformer_2=None,
                        local_files_only=True,
                        use_safetensors=True,
                        torch_dtype=torch.bfloat16,
                    )
                    self._pipe.text_encoder.eval().requires_grad_(False).to("cpu")
                    vae_mod = self._pipe.vae

                self._vae_wrapper = VAEWrapper(
                    vae_mod,
                    device=self.device,
                    config=VAEConfig(
                        precision=self.config.vae_precision,
                        tiling=self.config.vae_tiling,
                        residency=self.config.vae_residency,
                    ),
                )
                self.setup_breakdown_s["text_and_vae_s"] = time.perf_counter() - t0

                # 2. Priority 1 optimized finisher
                t0 = time.perf_counter()
                if self._finisher_override is not None:
                    self._finisher = self._finisher_override
                else:
                    self._finisher = FastPreviewFinisher(
                        self.config.preview_assets_dir,
                        device=self.device,
                        rife_batch_size=self.config.rife_batch_size,
                        qa_workers=self.config.qa_workers,
                    )
                self.setup_breakdown_s["finisher_rife_qa_s"] = time.perf_counter() - t0

                # 3. Register expert loaders
                for part in ("high", "low"):
                    loader = (
                        (lambda p=part: self._expert_loader_override(p))
                        if self._expert_loader_override is not None
                        else self._build_live_expert_loader(part)
                    )
                    self.residency.register_expert_loader(part, loader)

                if warmup_experts:
                    self.residency.warmup_residents()

                self.cold_init_s = time.perf_counter() - t_total
                self._initialized = True
                return {
                    "status": "ok",
                    "cold_init_s": self.cold_init_s,
                    "provenance": provenance_info,
                    "setup_breakdown_s": self._exclusive_setup_breakdown(),
                    "residency": self.residency.status_report(),
                }
            except BaseException:
                # Guarantee partial init failure cleans up allocated GPU/CPU state without masking error
                self._initialized = False
                self.residency.offload_all_experts_to_cpu()
                if self._vae_wrapper is not None:
                    try:
                        self._vae_wrapper.shutdown()
                    except Exception:
                        pass
                    self._vae_wrapper = None
                if self._pipe is not None:
                    try:
                        if hasattr(self._pipe, "text_encoder") and self._pipe.text_encoder is not None:
                            self._pipe.text_encoder.to("cpu")
                    except Exception:
                        pass
                    self._pipe = None
                if self._finisher is not None:
                    if hasattr(self._finisher, "shutdown"):
                        try:
                            self._finisher.shutdown()
                        except Exception:
                            pass
                    self._finisher = None
                gc.collect()
                raise

    def _exclusive_setup_breakdown(self) -> dict[str, float]:
        """Return mutually exclusive cold setup timings (NO double-counted warmup vs expert load)."""
        breakdown = dict(self.setup_breakdown_s)
        for part, sec in self.residency.load_times_s.items():
            breakdown[f"expert_{part}_load_s"] = float(sec)
        for part, sec in self.residency.warmup_move_times_s.items():
            breakdown[f"expert_{part}_warmup_move_s"] = float(sec)
        return breakdown

    @torch.inference_mode()
    def _encode_prompt_cached(self, prompt: str, *, role: str) -> tuple[torch.Tensor, bool, float]:
        key = self.prompt_cache.make_key(
            model_revision=self.model_revision,
            text_encoder_digest=PINNED_OFFICIAL_WAN_LOCK_SHA256[:16],
            tokenizer_digest=self.model_revision[:16],
            max_sequence_length=512,
            dtype=torch.bfloat16,
            role=role,
            prompt=prompt,
        )

        def _encode() -> torch.Tensor:
            for _attempt in range(2):
                try:
                    if self._text_encoder_fn_override is not None:
                        return self._text_encoder_fn_override(prompt, role)
                    assert self._pipe is not None
                    te_device = torch.device("cpu")
                    if (
                        not self.residency.prompt_encode_forced_cpu
                        and self.device.type == "cuda"
                        and torch.cuda.is_available()
                    ):
                        free_b, _ = torch.cuda.mem_get_info(self.device)
                        if free_b >= int(13.5 * (1024 ** 3)):
                            te_device = self.device
                    self._pipe.text_encoder.to(te_device)
                    try:
                        pos_emb, _ = self._pipe.encode_prompt(
                            prompt=prompt,
                            negative_prompt=None,
                            do_classifier_free_guidance=False,
                            max_sequence_length=512,
                            device=te_device,
                            dtype=torch.bfloat16,
                        )
                        return pos_emb.detach().to("cpu")
                    finally:
                        if te_device.type == "cuda":
                            self._pipe.text_encoder.to("cpu")
                            torch.cuda.empty_cache()
                except Exception as exc:
                    if not _is_cuda_oom(exc):
                        raise
                    recovery = self.residency.handle_oom("prompt_encoding", exc)
                    if not recovery["retry"]:
                        raise
            raise RuntimeError("Prompt encoding exhausted OOM recovery")

        return self.prompt_cache.get_or_encode(key, _encode)

    def _collect_lora_hashes_from_loaded_state(self, denoise_meta: dict[str, Any]) -> dict[str, str]:
        """Collect LoRA hashes across lazy loads, prequantized manifests, merged experts, and runtime hooks."""
        hashes: dict[str, str] = dict(self._lora_hashes)
        if self._verified_prequant_manifest and self._verified_prequant_manifest.get("lora_merged"):
            for part in ("high", "low"):
                lh = (self._verified_prequant_manifest.get("lora_hashes") or {}).get(part)
                if lh:
                    hashes[part] = str(lh)
        for part, sha in (denoise_meta.get("lora_hashes_observed") or {}).items():
            if sha and sha != "unknown":
                hashes[part] = str(sha)
        for part in ("high", "low"):
            if part in self.residency._experts:
                state = get_model_lora_state(self.residency._experts[part])
                if state and state.get("adapter_sha256") and state["adapter_sha256"] not in ("unknown", ""):
                    hashes[part] = str(state["adapter_sha256"])
        return hashes

    @torch.inference_mode()
    def render(
        self,
        *,
        reference_rgb: np.ndarray,
        reference_sha256: str,
        profile_name: str = "p4",
        prompt: str | None = None,
        negative_prompt: str | None = None,
        prompt_variant: str | None = None,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        frames: int = DEFAULT_FRAMES,
        seed: int = DEFAULT_SEED,
        lora_strength: float = DEFAULT_LORA_STRENGTH,
        attention_backend: AttentionBackend | None = None,
        vae_tiling: str | None = None,
        rife_batch_size: int | None = None,
        allow_experimental_conditioning: bool = False,
        audit_input: bool = False,
        run_diagnostics: bool | None = None,
        enforce_p2_controls: bool = False,
        run_id: str | None = None,
    ) -> tuple[bytes, RunTelemetry, dict[str, Any]]:
        """Generate + finish + QA-verify one vertical preview clip. Returns (mp4_bytes, telemetry, raw_artifacts)."""
        wall_start = time.perf_counter()

        if profile_name not in FAST_PREVIEW_PROFILES:
            raise ValueError(f"Unknown profile {profile_name!r}")
        profile = FAST_PREVIEW_PROFILES[profile_name]

        # Enforce merged LoRA compatibility upfront before running heavy stages
        if profile.lightning and self._lora_permanently_merged:
            if abs(float(lora_strength) - self._merged_lora_strength) > 1e-6:
                raise ContractValidationError(
                    f"Requested lora_strength={lora_strength} conflicts with permanently merged "
                    f"expert strength={self._merged_lora_strength}"
                )
        elif not profile.lightning and self._lora_permanently_merged:
            raise ContractValidationError(
                f"Profile {profile.name!r} has lightning=False, incompatible with permanently merged LoRA experts"
            )

        requested_vae_tiling = vae_tiling if vae_tiling is not None else self.config.vae_tiling
        if requested_vae_tiling not in ("off", "on", "auto_on_oom"):
            raise ValueError(f"Unsupported vae_tiling: {requested_vae_tiling!r}")
        requested_rife_batch = int(rife_batch_size) if rife_batch_size is not None else int(self.config.rife_batch_size)
        if not (1 <= requested_rife_batch <= 16):
            raise ValueError(f"rife_batch_size must be in [1, 16], got {requested_rife_batch}")

        pos_prompt = resolve_prompt(profile, custom_prompt=prompt, prompt_variant=prompt_variant)
        neg_prompt = (negative_prompt if negative_prompt is not None else P2_BASELINE_NEGATIVE) if profile.cfg > 1.0 else None
        eff_run_id = run_id or f"{profile.name}-{uuid.uuid4().hex[:8]}"
        attn = attention_backend or self.config.attention_backend
        do_diag = self.config.enable_diagnostics if run_diagnostics is None else run_diagnostics

        with self.residency.device_session():
            if not self._initialized:
                self.initialize(warmup_experts=False)

            if self.residency.vae_tiling_forced and requested_vae_tiling == "off":
                raise ContractValidationError(
                    "Requested vae_tiling='off' cannot be satisfied after worker OOM forced tiled VAE"
                )

            if self._render_count == 0:
                run_kind = "process_cold_first_render"
            elif profile.name not in self._seen_profiles:
                run_kind = "first_profile_use"
            else:
                run_kind = "warm_repeat"
            is_warm = run_kind == "warm_repeat"

            assert self._vae_wrapper is not None
            assert self._finisher is not None

            # Configure per-render VAE tiling state & reset independent VAE dtype observations
            prev_tiling = self._vae_wrapper.tiling_enabled
            if requested_vae_tiling == "on" or self.residency.vae_tiling_forced:
                self._vae_wrapper.enable_tiling()
            else:
                self._vae_wrapper.disable_tiling()
            self._vae_wrapper.reset_observations()

            # Reset per-render FP8 fallback event logs on already-loaded experts
            for mod in self.residency._experts.values():
                reset_fp8_telemetry(mod)

            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(self.device)
            self.residency.begin_request_counters()

            cond_bundle: dict[str, Any] | None = None
            denoised: torch.Tensor | None = None
            img_tensor: torch.Tensor | None = None
            pos_emb: torch.Tensor | None = None
            neg_emb: torch.Tensor | None = None
            rgb_gpu_uint8: torch.Tensor | None = None

            try:
                render_start = time.perf_counter()

                # 1. Cached prompt embeddings (EXCLUSIVE prompt_encode_s)
                pos_emb, pos_hit, pos_enc_s = self._encode_prompt_cached(pos_prompt, role="positive")
                neg_hit = True
                neg_enc_s = 0.0
                if profile.cfg > 1.0 and neg_prompt is not None:
                    neg_emb, neg_hit, neg_enc_s = self._encode_prompt_cached(neg_prompt, role="negative")
                prompt_cache_hit = pos_hit and (neg_hit if profile.cfg > 1.0 else True)
                prompt_encode_s = float(pos_enc_s + neg_enc_s)

                # 2. Fresh per-job reference conditioning + VAE encode (bounded OOM recovery)
                vae_encode_s = 0.0
                vae_transfer_s = 0.0
                cond_wall_s = 0.0
                img_tensor = _preprocess_anchor_to_tensor(reference_rgb, width, height)

                for _attempt in range(3):
                    vae_encode_s = 0.0
                    vae_transfer_s = 0.0
                    in_vae_encode = False
                    cond_t0 = time.perf_counter()

                    def _encode_video_latents(video_px: torch.Tensor) -> torch.Tensor:
                        nonlocal vae_encode_s, vae_transfer_s, in_vae_encode
                        in_vae_encode = True
                        try:
                            lat, v_meta = self._vae_wrapper.encode_video(video_px)
                        finally:
                            in_vae_encode = False
                        vae_encode_s += float(v_meta["vae_encode_s"])
                        vae_transfer_s += float(v_meta.get("vae_transfer_s", 0.0))
                        return lat

                    try:
                        cond_bundle = prepare_identity_conditioning(
                            image_tensor=img_tensor,
                            encode_video_latents_fn=_encode_video_latents,
                            profile=profile,
                            num_frames=frames,
                            seed=seed,
                            device=self.device,
                            allow_experimental_conditioning=allow_experimental_conditioning,
                        )
                        cond_wall_s = time.perf_counter() - cond_t0
                        break
                    except Exception as exc:
                        if not _is_cuda_oom(exc):
                            raise
                        oom_stage = "vae_encode" if in_vae_encode else "reference_conditioning"
                        recovery = self.residency.handle_oom(oom_stage, exc)
                        if recovery.get("action") == "enable_vae_tiling":
                            if requested_vae_tiling == "off":
                                raise
                            self._vae_wrapper.enable_tiling()
                        if not recovery["retry"]:
                            raise

                if cond_bundle is None:
                    raise RuntimeError("Reference conditioning failed after bounded OOM recovery")

                initial_noise_sha256 = str(cond_bundle["initial_noise_sha256"])
                # Strictly EXCLUSIVE reference conditioning time (excludes VAE encode & prompt encode)
                reference_conditioning_s = max(0.0, cond_wall_s - vae_encode_s - vae_transfer_s)
                conditioning_total_inclusive_s = prompt_encode_s + vae_encode_s + reference_conditioning_s

                # 3. Runtime LoRA adapters only when needed
                lora_entries: dict[str, list[Any]] = {}
                lora_hashes_for_run: dict[str, str] = dict(self._lora_hashes)
                if profile.lightning and not self._lora_permanently_merged:
                    for part in ("high", "low"):
                        entries, l_sha = self._get_lora_entries(part)
                        lora_entries[part] = entries
                        lora_hashes_for_run[part] = l_sha

                # 4. Two-expert Euler denoising with bounded OOM recovery (preserving deterministic noise!)
                denoise_meta: dict[str, Any] = {}
                for _attempt in range(2):
                    try:
                        denoised, denoise_meta = run_denoising(
                            residency=self.residency,
                            profile=profile,
                            latents=cond_bundle["latents"],
                            condition_fn=cond_bundle["condition_fn"],
                            positive_embeds=pos_emb,
                            negative_embeds=neg_emb,
                            lora_entries_by_part=lora_entries or None,
                            lora_hashes_by_part=lora_hashes_for_run or None,
                            lora_strength=float(lora_strength),
                            attention_backend=attn,
                            compute_dtype=torch.bfloat16,
                        )
                        break
                    except Exception as exc:
                        if not _is_cuda_oom(exc):
                            raise
                        recovery = self.residency.handle_oom("denoising", exc)
                        if not recovery["retry"]:
                            raise

                if denoised is None:
                    raise RuntimeError("Denoising failed after bounded OOM recovery")

                # 5. VAE decode with bounded 3-step OOM recovery (dual->seq -> enable tiling & RETRY -> abort)
                need_cpu_rgb = bool(
                    audit_input
                    or self.config.compute_rgb_hash
                    or not self.config.direct_gpu_handoff
                    or self.device.type != "cuda"
                )
                rgb_uint8: np.ndarray | None = None
                vae_dec_meta: dict[str, Any] = {}
                decoded_ok = False
                for _attempt in range(3):
                    try:
                        rgb_uint8, rgb_gpu_uint8, vae_dec_meta = self._vae_wrapper.decode_latents(
                            denoised,
                            return_gpu_uint8=self.config.direct_gpu_handoff,
                            return_cpu_uint8=need_cpu_rgb,
                        )
                        decoded_ok = True
                        break
                    except Exception as exc:
                        if not _is_cuda_oom(exc):
                            raise
                        recovery = self.residency.handle_oom("vae_decode", exc)
                        if recovery.get("action") == "enable_vae_tiling":
                            if requested_vae_tiling == "off":
                                raise
                            self._vae_wrapper.enable_tiling()
                        if not recovery["retry"]:
                            raise

                if not decoded_ok:
                    raise RuntimeError("VAE decode failed after bounded OOM recovery")

                vae_transfer_s += float(vae_dec_meta.get("vae_transfer_s", 0.0))
                rgb_sha256: str | None = (
                    hashlib.sha256(memoryview(rgb_uint8)).hexdigest() if rgb_uint8 is not None else None
                )
                total_render_s = time.perf_counter() - render_start

                # Free diffusion latents/conditioning immediately before RIFE finishing
                del cond_bundle, denoised, img_tensor, pos_emb, neg_emb
                cond_bundle = denoised = img_tensor = pos_emb = neg_emb = None

                # 6. Direct RGB handoff into Priority 1 finishing & mandatory full-frame QA (with OOM retry!)
                effective_rife_batch = 1 if self.residency.rife_batch_forced_one else requested_rife_batch
                finish_start = time.perf_counter()
                video_bytes: bytes | None = None
                finish_report: dict[str, Any] = {}
                decoded_rgb: np.ndarray | None = None
                for _attempt in range(2):
                    try:
                        video_bytes, finish_report, decoded_rgb = self._finisher.finish_rgb(
                            rgb_uint8,
                            anchor_rgb=reference_rgb,
                            frames_gpu_uint8=rgb_gpu_uint8,
                            rife_batch_size=effective_rife_batch,
                            audit_input=audit_input,
                            return_decoded_rgb=do_diag,
                        )
                        break
                    except Exception as exc:
                        if not _is_cuda_oom(exc):
                            raise
                        recovery = self.residency.handle_oom(
                            "rife_finishing",
                            exc,
                            current_rife_batch_size=effective_rife_batch,
                        )
                        if recovery.get("action") == "reduce_rife_batch_to_1":
                            effective_rife_batch = 1
                        if not recovery["retry"]:
                            raise

                if video_bytes is None:
                    raise RuntimeError("RIFE finishing failed after bounded OOM recovery")

                total_finish_s = time.perf_counter() - finish_start
                del rgb_gpu_uint8
                rgb_gpu_uint8 = None

                # 7. Stage 9 optional diagnostics (timed separately from render + finish)
                diag_start = time.perf_counter()
                motion_rows = None
                diagnostics_summary: dict[str, Any] = {}
                if do_diag:
                    if decoded_rgb is not None:
                        motion_rows = track_delivery_motion_and_detail(
                            decoded_rgb,
                            assets_dir=self.config.preview_assets_dir,
                        )
                    gate_bundle = evaluate_quality_gate(
                        finish_report["after_rows"],
                        24,
                        motion_rows=motion_rows,
                    )
                    diagnostics_summary = gate_bundle["diagnostics"]
                diagnostics_s = time.perf_counter() - diag_start

                # Collect canonical per-expert FP8 inventory & independent runtime VAE precision observation
                dtype_inv: dict[str, Any] = {}
                compute_precision: dict[str, Any] = {}
                fp8_fallback_events: dict[str, list[dict[str, Any]]] = {}
                torchao_converted_layers: dict[str, int] = {}
                for part in ("high", "low"):
                    if part in self.residency._experts:
                        part_meta = self.residency.expert_metadata(part)
                        exp_names = part_meta.get("quantized_layer_names") or part_meta.get("fp8_layer_names")
                        exp_count = (
                            None
                            if self.config.fp8_source == "bf16_baseline"
                            else int(self.config.expected_fp8_layers_per_expert)
                        )
                        req_mode = (
                            ComputeExecutionMode.BF16_BASELINE.value
                            if self.config.fp8_source == "bf16_baseline"
                            else str(
                                part_meta.get("requested_compute_mode")
                                or _resolve_expected_mode_label(self.config.fp8_backend, self.config.fp8_execution_mode)
                            )
                        )
                        inv = collect_dtype_inventory(
                            self.residency._experts[part],
                            part=part,
                            expected_quantized_layer_count=exp_count,
                            expected_quantized_layer_names=exp_names,
                            requested_compute_mode=req_mode,
                        )
                        dtype_inv[part] = inv
                        fp8_fallback_events[part] = list(inv.get("unexpected_fallback_events") or [])
                        torchao_converted_layers[part] = int(inv.get("torchao_converted_layer_count", 0))
                        compute_precision[part] = {
                            "requested_compute_mode": inv["requested_compute_mode"],
                            "observed_compute_modes": inv["observed_compute_modes"],
                            "observed_mode_invocation_counts": inv["observed_mode_invocation_counts"],
                            "effective_fp8_modes": inv["effective_fp8_modes"],
                            "actual_converted_layer_count": inv["actual_converted_layer_count"],
                            "actual_executed_layer_count": inv["actual_executed_layer_count"],
                            "expected_quantized_layer_count": inv["expected_quantized_layer_count"],
                            "fallback_reasons": inv["fp8_fallback_reasons"],
                            "fallback_event_count": len(fp8_fallback_events[part]),
                            "torchao_converted_layer_count": torchao_converted_layers[part],
                            "meta": part_meta,
                        }

                vae_precision_obs = self._vae_wrapper.observed_precision_summary()
                observed_vae_precision = str(vae_precision_obs["effective_execution_precision"])

                lora_hashes_final = self._collect_lora_hashes_from_loaded_state(denoise_meta)
                eff_lora_strengths = dict(
                    denoise_meta.get("lora_strength_effective")
                    or {"high": float(lora_strength) if profile.lightning else 0.0, "low": float(lora_strength) if profile.lightning else 0.0}
                )

                mem_snap = gpu_memory_snapshot(self.device)
                res_status = self.residency.status_report()
                ftimes = finish_report["timings_ms"]
                transfer_total = sum(res_status["transfer_stats_s"].values())
                process_transfer_total = sum(res_status["cumulative_transfer_stats_s"].values())
                output_sha256 = hashlib.sha256(video_bytes).hexdigest()
                wall_clock_s = time.perf_counter() - wall_start

                qa_after = finish_report["after"]
                qa_decision = str(qa_after["decision"])
                qa_hold_reasons = list(qa_after["hold_reasons"])
                expert_meta_map = {p: self.residency.expert_metadata(p) for p in ("high", "low")}
                expected_ref_sha = self.lock.get("reference_portrait", {}).get("sha256")
                eligible, disq_reasons = evaluate_benchmark_eligibility(
                    fp8_source=self.config.fp8_source,
                    fp8_execution_mode=self.config.fp8_execution_mode,
                    fp8_backend=self.config.fp8_backend,
                    residency_requested=self.residency.requested_mode,
                    residency_actual=self.residency.active_mode,
                    vae_precision_requested=self.config.vae_precision,
                    vae_precision_actual=observed_vae_precision,
                    vae_precision_observation=vae_precision_obs,
                    qa_decision=qa_decision,
                    qa_hold_reasons=qa_hold_reasons,
                    diagnostics_enabled=bool(do_diag),
                    diagnostics_summary=diagnostics_summary,
                    motion_rows=motion_rows,
                    request_oom_count=int(res_status["request_oom_count"]),
                    process_oom_count_total=int(res_status["oom_count"]),
                    fp8_fallback_events=fp8_fallback_events,
                    dtype_inv=dtype_inv,
                    expert_metadata=expert_meta_map,
                    expected_fp8_layers_per_expert=int(self.config.expected_fp8_layers_per_expert),
                    output_sha256=output_sha256,
                    initial_noise_sha256=initial_noise_sha256,
                    reference_sha256=reference_sha256,
                    per_step_denoise=list(denoise_meta["steps"]),
                    expected_step_count=profile.steps,
                    enforce_p2_controls=enforce_p2_controls,
                    expected_reference_sha256=expected_ref_sha,
                    seed=seed,
                    profile_name=profile.name,
                )

                setup_excl = self._exclusive_setup_breakdown()
                prequant_load_total = (
                    sum(self.residency.load_times_s.values())
                    if self.config.fp8_source == "prequantized_safetensors"
                    else 0.0
                )
                high_meta = self.residency.expert_metadata("high")
                core_compute_s = total_render_s + total_finish_s
                telemetry = RunTelemetry(
                    run_id=eff_run_id,
                    status="ok",
                    error=None,
                    profile=profile.name,
                    conditioning_mode=profile.conditioning_mode.value,
                    run_kind=run_kind,
                    is_warm_request=is_warm,
                    environment=self.environment,
                    model_hashes=dict(self.model_hashes),
                    quantization_implementation=str(high_meta.get("quantization_implementation", self.config.fp8_source)),
                    quantization_source=str(high_meta.get("quantization_source", self.config.fp8_source)),
                    actual_tensor_dtypes=dtype_inv,
                    attention_backend_requested=str(denoise_meta.get("attention_backend_requested", attn.value)),
                    effective_attention_backend=str(denoise_meta.get("effective_attention_backend", attn.value)),
                    attention_kernel_observed=str(denoise_meta.get("attention_kernel_observed", "unknown_uninstrumented_sdpa")),
                    actual_compute_precision=compute_precision,
                    lora_hashes=lora_hashes_final,
                    lora_strengths=eff_lora_strengths,
                    lora_strength_requested=float(denoise_meta.get("lora_strength_requested", 0.0)),
                    lora_strength_effective=eff_lora_strengths,
                    lora_mode=denoise_meta.get("expert_lora_modes", {}),
                    seed=seed,
                    prompt=pos_prompt,
                    negative_prompt=neg_prompt,
                    prompt_cache_hit=prompt_cache_hit,
                    input_image_sha256=reference_sha256,
                    initial_noise_sha256=initial_noise_sha256,
                    native_width=width,
                    native_height=height,
                    native_frames=frames,
                    step_count=profile.steps,
                    expert_split=profile.split,
                    sigma_schedule=list(denoise_meta["sigma_schedule"]),
                    vae_precision_requested=self.config.vae_precision,
                    vae_precision=observed_vae_precision,
                    vae_precision_observation=vae_precision_obs,
                    vae_tiling_requested=requested_vae_tiling,
                    vae_tiling=self._vae_wrapper.tiling_enabled,
                    rife_batch_size_requested=requested_rife_batch,
                    rife_batch_size_effective=int(finish_report.get("rife_batch_size", effective_rife_batch)),
                    residency_mode_requested=self.residency.requested_mode.value,
                    residency_mode_actual=self.residency.active_mode.value,
                    cold_construct_s=self.cold_construct_s,
                    manifest_verify_s=self.manifest_verify_s,
                    provenance_verify_s=float(self.setup_breakdown_s.get("provenance_verify_s", 0.0)),
                    prequantized_load_s=float(prequant_load_total),
                    cold_init_s=self.cold_init_s,
                    setup_s=sum(setup_excl.values()),
                    setup_breakdown_s=setup_excl,
                    prompt_encode_s=prompt_encode_s,
                    vae_encode_s=vae_encode_s,
                    reference_conditioning_s=reference_conditioning_s,
                    conditioning_total_inclusive_s=conditioning_total_inclusive_s,
                    model_transfer_s=transfer_total,
                    process_model_transfer_s_total=process_transfer_total,
                    vae_transfer_s=vae_transfer_s,
                    transfer_breakdown_s=dict(res_status["transfer_stats_s"]),
                    per_step_denoise=list(denoise_meta["steps"]),
                    high_expert_s=float(denoise_meta["high_denoise_s"]),
                    low_expert_s=float(denoise_meta["low_denoise_s"]),
                    vae_decode_s=float(vae_dec_meta["vae_decode_s"]),
                    rife_s=float(ftimes.get("rife", 0.0)) / 1000.0,
                    upscale_s=float(ftimes.get("lanczos_and_i420", 0.0)) / 1000.0,
                    encode_mux_s=float(ftimes.get("encode_mux", 0.0)) / 1000.0,
                    verify_decode_s=float(ftimes.get("verify_decode", 0.0)) / 1000.0,
                    input_qa_s=float(ftimes.get("input_qa", 0.0)) / 1000.0,
                    qa_s=float(ftimes.get("delivery_qa", 0.0)) / 1000.0,
                    diagnostics_s=diagnostics_s,
                    total_render_s=total_render_s,
                    total_finish_s=total_finish_s,
                    total_warm_request_s=core_compute_s,
                    core_compute_turnaround_s=core_compute_s,
                    engine_wall_clock_turnaround_s=wall_clock_s,
                    worker_request_turnaround_s=None,
                    wall_clock_request_s=wall_clock_s,
                    peak_allocated_gpu_bytes=mem_snap["peak_allocated_bytes"],
                    peak_reserved_gpu_bytes=mem_snap["peak_reserved_bytes"],
                    fallback_history=res_status["request_fallback_history"],
                    request_fallback_history=res_status["request_fallback_history"],
                    process_fallback_history_total=res_status["fallback_history"],
                    oom_count=int(res_status["request_oom_count"]),
                    request_oom_count=int(res_status["request_oom_count"]),
                    process_oom_count_total=int(res_status["oom_count"]),
                    fp8_fallback_events=fp8_fallback_events,
                    torchao_converted_layers=torchao_converted_layers,
                    rgb_sha256=rgb_sha256,
                    output_sha256=output_sha256,
                    qa_decision=qa_decision,
                    qa_hold_reasons=qa_hold_reasons,
                    qa_summary=qa_after,
                    benchmark_eligible=eligible,
                    benchmark_disqualification_reasons=disq_reasons,
                    diagnostics=diagnostics_summary,
                    vae_numerical=vae_dec_meta,
                )
                self._render_count += 1
                self._seen_profiles.add(profile.name)
                return video_bytes, telemetry, {
                    "finish_report": finish_report,
                    "motion_rows": motion_rows,
                }
            finally:
                # Guarantee transient tensor cleanup and tiling restoration even on failure
                del cond_bundle, denoised, img_tensor, pos_emb, neg_emb, rgb_gpu_uint8
                if self._vae_wrapper is not None and not self.residency.vae_tiling_forced:
                    if prev_tiling:
                        self._vae_wrapper.enable_tiling()
                    else:
                        self._vae_wrapper.disable_tiling()

    def shutdown(self) -> None:
        """Release all model, VAE, pipeline, finisher, and cache references cleanly."""
        with self.residency._device_lock:
            self.residency.shutdown()
            self.prompt_cache.clear()
            self.lora_cache.clear()
            if self._vae_wrapper is not None:
                try:
                    self._vae_wrapper.shutdown()
                except Exception:
                    pass
                self._vae_wrapper = None
            if self._pipe is not None:
                try:
                    if hasattr(self._pipe, "text_encoder") and self._pipe.text_encoder is not None:
                        self._pipe.text_encoder.to("cpu")
                except Exception:
                    pass
                self._pipe = None
            if self._finisher is not None:
                if hasattr(self._finisher, "shutdown"):
                    try:
                        self._finisher.shutdown()
                    except Exception:
                        pass
                self._finisher = None
            self._initialized = False
            gc.collect()


def build_prequantized_fp8_artifacts(
    *,
    weights_dir: Path,
    output_dir: Path,
    granularity: FP8Granularity = FP8Granularity.PER_ROW,
    merge_lightx2v: bool = True,
    lora_strength: float = DEFAULT_LORA_STRENGTH,
    staging_receipt: Path | None = None,
    staging_receipt_sha256: str | None = None,
    # Internal test-only dependency injection hooks (never exposed via operational CLI):
    _model_loader_override: Callable[[str], nn.Module] | None = None,
    _lora_loader_override: Callable[[str], tuple[list[Any], str]] | None = None,
    _source_shards_override: Callable[[str], dict[str, str]] | None = None,
    _verify_official_override: Callable[[], None] | None = None,
    _before_publish_hook: Callable[[Path], None] | None = None,
) -> Path:
    """Offline conversion tool: Verified Official Wan 2.2 Diffusers (+ optional LightX2V V1) -> pure-safetensors FP8.

    Atomic & non-destructive publication (Priority 3A.3):
      - Refuses to overwrite or touch any non-empty destination `output_dir`, guaranteeing
        previously validated prequantized checkpoints can NEVER be deleted, corrupted, or mixed
        with partial new outputs. Always target a fresh versioned output directory.
      - Enforces official weight verification whenever real model loaders are active (`_verify_official_override`
        is rejected unless `_model_loader_override` is explicitly injected for synthetic tests).
      - Stages all artifacts in a sibling temporary directory on the same filesystem and publishes
        the complete directory in a SINGLE atomic rename only after both experts, manifest, and
        manifest SHA-256 complete cleanly.
      - On ANY error, deletes the staging directory completely (never deleting pre-existing valid
        outputs), writes structured failure evidence to `<output_dir>.conversion_failure.json`,
        and re-raises.
    """
    import shutil

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")

    # Enforce verification invariant: real loaders cannot bypass official source checks
    if _verify_official_override is not None and _model_loader_override is None:
        raise ValueError(
            "_verify_official_override is forbidden when loading real Wan Diffusers weights; "
            "permitted only with synthetic _model_loader_override injection"
        )
    if merge_lightx2v and _verify_official_override is not None and _lora_loader_override is None:
        raise ValueError(
            "_verify_official_override with merge_lightx2v=True requires synthetic _lora_loader_override"
        )

    output_dir = Path(output_dir)
    failure_evidence_path = output_dir.parent / f"{output_dir.name}.conversion_failure.json"

    def _write_failure_record(stage: str, exc: BaseException) -> None:
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        failure_record = {
            "status": "failed",
            "stage": stage,
            "target_output_dir": str(output_dir),
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "granularity": granularity.value,
            "lora_merged": bool(merge_lightx2v),
            "lora_strength": float(lora_strength) if merge_lightx2v else 0.0,
            "timestamp_utc": time.time(),
        }
        failure_evidence_path.write_text(
            json.dumps(failure_record, indent=2, sort_keys=True), encoding="utf-8"
        )

    # Reject existing non-empty destination directory BEFORE creating or modifying anything!
    if output_dir.exists():
        if not output_dir.is_dir():
            err = FileExistsError(f"Target output path exists and is not a directory: {output_dir}")
            _write_failure_record("validate_destination", err)
            raise err
        if any(output_dir.iterdir()):
            err = FileExistsError(
                f"Refusing to overwrite non-empty prequantized destination {output_dir}; "
                "use a fresh versioned output directory to preserve existing validated checkpoints."
            )
            _write_failure_record("validate_destination", err)
            raise err

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_tmp = output_dir.parent / f".{output_dir.name}.staging_{uuid.uuid4().hex[:10]}"
    stage_tmp.mkdir(parents=True, exist_ok=False)

    current_stage = "load_locks"
    try:
        lock = load_fp8_lock()
        fp8_lock_sha = lock_digest()
        src_repo = lock["official_diffusers_source"]["repo"]
        src_rev = lock["official_diffusers_source"]["revision"]
        lora_repo = lock["lightx2v_v1_adapters"]["repo"]
        lora_rev = lock["lightx2v_v1_adapters"]["revision"]

        current_stage = "verify_official_source"
        if _verify_official_override is not None:
            _verify_official_override()
        else:
            req_components = ["core_config", "transformer", "transformer_2"]
            if merge_lightx2v:
                req_components.append("lightx2v_v1")
            verify_official_wan_tree(
                weights_dir,
                components=req_components,
                receipt_path=staging_receipt,
                expected_receipt_sha256=staging_receipt_sha256,
            )

        lora_cache = LightX2VAdapterCache()
        experts_meta: dict[str, Any] = {}
        lora_hashes: dict[str, str] = {}

        for part, subdir in (("high", "transformer"), ("low", "transformer_2")):
            current_stage = f"load_expert_{part}"
            if _model_loader_override is not None:
                model = _model_loader_override(part).eval().requires_grad_(False)
            else:
                from diffusers import WanTransformer3DModel

                model_path = ensure_contained_path(weights_dir, subdir)
                model = WanTransformer3DModel.from_pretrained(
                    str(model_path),
                    local_files_only=True,
                    torch_dtype=torch.bfloat16,
                    use_safetensors=True,
                    low_cpu_mem_usage=True,
                ).eval().requires_grad_(False)

            if merge_lightx2v:
                current_stage = f"merge_lora_{part}"
                if _lora_loader_override is not None:
                    entries, l_sha = _lora_loader_override(part)
                else:
                    l_path, l_rec = verify_lightx2v_v1_adapter(weights_dir, part, lock=lock)
                    entries, l_sha = lora_cache.load(part, l_path, expected_sha256=l_rec["sha256"], strict_count=True)
                lora_hashes[part] = l_sha
                model, _ = merge_lightx2v_into_model_copy(
                    model, entries, part=part, strength=float(lora_strength), adapter_sha256=l_sha, in_place=True
                )

            current_stage = f"quantize_export_{part}"
            q_cfg = FP8QuantConfig(
                backend="scaled_fp8_linear",
                granularity=granularity,
                execution_mode=(
                    ComputeExecutionMode.FP8_NATIVE_ROWWISE
                    if granularity == FP8Granularity.PER_ROW
                    else ComputeExecutionMode.FP8_NATIVE_TENSORWISE
                ),
                compute_dtype=torch.bfloat16,
            )
            q_meta = quantize_module_fp8(model, q_cfg)
            out_name = f"wan22_i2v_{part}_fp8_{granularity.value}{'_lora_v1' if merge_lightx2v else ''}.safetensors"
            staged_path = stage_tmp / out_name
            export_scaled_fp8_safetensors(
                model,
                staged_path,
                metadata={
                    "source_repo": src_repo,
                    "source_revision": src_rev,
                    "source_lock_sha256": PINNED_OFFICIAL_WAN_LOCK_SHA256,
                    "fp8_lock_sha256": fp8_lock_sha,
                    "part": part,
                    "granularity": granularity.value,
                    "lora_merged": bool(merge_lightx2v),
                    "lora_strength": float(lora_strength) if merge_lightx2v else 0.0,
                    "lora_sha256": lora_hashes.get(part, ""),
                    "quantized_layer_count": int(q_meta["quantized_layer_count"]),
                    "quantized_layer_names": list(q_meta["quantized_layer_names"]),
                    "preserved_linears": list(q_meta["preserved_linears"]),
                },
            )
            shards_map = (
                _source_shards_override(part)
                if _source_shards_override is not None
                else official_expert_shard_digests(part)
            )
            experts_meta[part] = {
                "file": out_name,  # Pure relative filename resolved against manifest_path.parent
                "role": part,
                "size": staged_path.stat().st_size,
                "sha256": sha256_file(staged_path),
                "quantized_layer_count": int(q_meta["quantized_layer_count"]),
                "quantized_layer_names": list(q_meta["quantized_layer_names"]),
                "preserved_linears": list(q_meta["preserved_linears"]),
                "source_shards_sha256": shards_map,
            }
            del model
            gc.collect()

        current_stage = "write_manifest"
        manifest = {
            "schema_version": 2,
            "source_repo": src_repo,
            "source_revision": src_rev,
            "source_lock_sha256": PINNED_OFFICIAL_WAN_LOCK_SHA256,
            "fp8_lock_sha256": fp8_lock_sha,
            "quantization_format": "scaled_fp8_diffusers_v1",
            "granularity": granularity.value,
            "lora_repo": lora_repo,
            "lora_revision": lora_rev,
            "lora_merged": bool(merge_lightx2v),
            "lora_strength": float(lora_strength) if merge_lightx2v else 0.0,
            "lora_hashes": lora_hashes,
            "experts": experts_meta,
        }
        staged_manifest = stage_tmp / "prequantized.manifest.json"
        staged_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        m_sha = sha256_file(staged_manifest)
        staged_sha = stage_tmp / "prequantized.manifest.json.sha256"
        staged_sha.write_text(f"{m_sha}  prequantized.manifest.json\n", encoding="utf-8")

        if _before_publish_hook is not None:
            current_stage = "before_publish_hook"
            _before_publish_hook(stage_tmp)

        # Single atomic directory publication: impossible to leave mixed old/new or half-promoted files
        current_stage = "atomic_publish_directory"
        if output_dir.exists():
            # Re-verify empty right before removing the empty placeholder directory
            if any(output_dir.iterdir()):
                raise FileExistsError(
                    f"Destination directory became non-empty prior to atomic publication: {output_dir}"
                )
            output_dir.rmdir()
        stage_tmp.rename(output_dir)

        if failure_evidence_path.exists():
            failure_evidence_path.unlink()
        return output_dir / "prequantized.manifest.json"
    except Exception as exc:
        # Clean up ONLY our staging directory; NEVER delete or alter pre-existing valid directories
        shutil.rmtree(stage_tmp, ignore_errors=True)
        _write_failure_record(current_stage, exc)
        raise

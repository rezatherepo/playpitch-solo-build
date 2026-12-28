"""Standalone opt-in RunPod Serverless handler for PlayPitch Priority 3A.1 fast preview.

Security & QA Guarantees:
  - Zero third-party HTTP dependencies (`urllib.request` via `storage.py`; NO `requests`).
  - Strict whitelist & type validation via `validate_fast_preview_job`.
  - Validates request compatibility against active engine config BEFORE downloading inputs
    or initializing heavy GPU resources (`validate_job_compatibility`).
  - Trusted host allowlist, HTTPS-only production policy, redirect blocking, streaming byte
    cap, decoded pixel cap, and strict error sanitization (no signed URL query strings or
    response bodies ever leak into error payloads).
  - Zero customer upload on ANY QA hold (`PREVIEW_QA_HOLD`, nonretryable).
  - Optional `runpod` import occurs ONLY under `__main__` so benchmark/CPU environments do not
    need `runpod` or its transitive `paramiko` (LGPL-2.1) dependency installed.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import os
from pathlib import Path
import time
from typing import Any

from .contract import (
    ContractValidationError,
    FastPreviewJobSpec,
    validate_fast_preview_job,
    validate_spec_against_engine_config,
)
from .denoiser import AttentionBackend
from .engine import EngineConfig, FastPreviewEngine
from .fp8_linear import ComputeExecutionMode, FP8Granularity
from .residency import ExecutionMode
from .storage import (
    StorageError,
    decode_verified_rgb_image,
    download_verified_bytes,
    put_verified_bytes,
    sanitize_error_message,
)


class FastPreviewWorkerError(Exception):
    def __init__(self, code: str, message: str, retryable: bool = False) -> None:
        clean = sanitize_error_message(message)
        super().__init__(clean)
        self.code = code
        self.message = clean
        self.retryable = retryable


def download_input(url: str, dest: Path) -> Path:
    """Download validated image bytes to `dest` with strict host, redirect, and byte limits."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        raw = download_verified_bytes(url, field_name="inputs.photos[0].url")
    except StorageError as exc:
        raise FastPreviewWorkerError(exc.code, exc.message, retryable=exc.retryable) from None
    dest.write_bytes(raw)
    return dest


def put_verified_output(put_url: str, content: bytes, content_type: str = "video/mp4") -> None:
    """Upload verified MP4 output with strict host, redirect, and sanitized error handling."""
    try:
        put_verified_bytes(put_url, content, content_type=content_type, field_name="output.putUrl")
    except StorageError as exc:
        raise FastPreviewWorkerError(exc.code, exc.message, retryable=exc.retryable) from None


def _engine_config_from_env() -> EngineConfig:
    weights_dir = Path(os.environ.get("PP_WAN_WEIGHTS", "/opt/wan-weights"))
    assets_dir = Path(os.environ.get("PP_PREVIEW_ASSETS", "/opt/preview-models"))
    prequant = os.environ.get("PP_PREQUANTIZED_MANIFEST")
    prequant_sha = os.environ.get("PP_PREQUANTIZED_MANIFEST_SHA256")
    receipt = os.environ.get("PP_STAGING_RECEIPT")
    receipt_sha = os.environ.get("PP_STAGING_RECEIPT_SHA256")
    return EngineConfig(
        weights_dir=weights_dir,
        preview_assets_dir=assets_dir,
        device=os.environ.get("PP_DEVICE", "cuda"),
        fp8_source=os.environ.get("PP_FP8_SOURCE", "official_diffusers_quantize"),
        fp8_backend=os.environ.get("PP_FP8_BACKEND", "scaled_fp8_linear"),
        fp8_granularity=FP8Granularity(os.environ.get("PP_FP8_GRANULARITY", "per_row")),
        fp8_execution_mode=ComputeExecutionMode(
            os.environ.get("PP_FP8_EXECUTION_MODE", ComputeExecutionMode.FP8_NATIVE_ROWWISE.value)
        ),
        lora_merge_before_quant=os.environ.get("PP_LORA_MERGE_BEFORE_QUANT", "1") == "1",
        merged_lora_strength=float(os.environ.get("PP_MERGED_LORA_STRENGTH", "1.0")),
        prequantized_manifest=Path(prequant) if prequant else None,
        prequantized_manifest_sha256=prequant_sha,
        staging_receipt=Path(receipt) if receipt else None,
        staging_receipt_sha256=receipt_sha,
        execution_mode=ExecutionMode(os.environ.get("PP_EXECUTION_MODE", ExecutionMode.AUTO.value)),
        vae_precision=os.environ.get("PP_VAE_PRECISION", "fp32"),
        vae_tiling=os.environ.get("PP_VAE_TILING", "auto_on_oom"),
        attention_backend=AttentionBackend(
            os.environ.get("PP_ATTENTION_BACKEND", AttentionBackend.FLASH_OR_MEM_EFFICIENT.value)
        ),
        compile_mode=os.environ.get("PP_COMPILE_MODE", "none"),
        rife_batch_size=int(os.environ.get("PP_RIFE_BATCH_SIZE", "8")),
        warmup_on_init=os.environ.get("PP_WARMUP_ON_INIT", "0") == "1",
    )


@lru_cache(maxsize=1)
def get_engine() -> FastPreviewEngine:
    return FastPreviewEngine(_engine_config_from_env())


def handle_fast_preview_job(
    job: dict[str, Any],
    *,
    engine: FastPreviewEngine | None = None,
) -> dict[str, Any]:
    """Process one `wan22_fast_preview` job. Validates config BEFORE download; never uploads on HOLD."""
    started = time.time()
    req_perf_start = time.perf_counter()
    job_input = job.get("input") or {}
    try:
        spec: FastPreviewJobSpec = validate_fast_preview_job(job_input)

        # Validate compatibility against active/configured engine BEFORE downloading input or initializing GPU!
        if engine is not None:
            resolved_cfg = engine.validate_job_compatibility(spec)
            active_engine = engine
        else:
            env_cfg = _engine_config_from_env()
            validate_spec_against_engine_config(spec, env_cfg)
            active_engine = get_engine()
            resolved_cfg = active_engine.validate_job_compatibility(spec)

        # Download & safely decode identity photo (host allowlist, redirect block, byte & pixel caps)
        raw_bytes = download_verified_bytes(spec.reference_photo_url, field_name="inputs.photos[0].url")
        ref_sha = hashlib.sha256(raw_bytes).hexdigest()
        ref_rgb = decode_verified_rgb_image(raw_bytes)

        video_bytes, telemetry, _ = active_engine.render(
            reference_rgb=ref_rgb,
            reference_sha256=ref_sha,
            profile_name=spec.profile.name,
            prompt=spec.prompt,
            negative_prompt=spec.negative_prompt,
            width=spec.width,
            height=spec.height,
            frames=spec.frames,
            seed=spec.seed,
            lora_strength=float(resolved_cfg["lora_strength_requested"]),
            attention_backend=spec.attention_backend,
            vae_tiling=str(resolved_cfg["vae_tiling_requested"]),
            rife_batch_size=int(resolved_cfg["rife_batch_size_requested"]),
            allow_experimental_conditioning=spec.allow_experimental_conditioning,
            audit_input=spec.audit_input,
        )

        # HARD QUALITY GATE: zero upload on ANY hold flag
        if telemetry.qa_decision != "PASS" or telemetry.qa_hold_reasons:
            worker_turnaround_s = time.perf_counter() - req_perf_start
            if hasattr(telemetry, "worker_request_turnaround_s"):
                telemetry.worker_request_turnaround_s = worker_turnaround_s
            return {
                "ok": False,
                "error": {
                    "code": "PREVIEW_QA_HOLD",
                    "message": ", ".join(telemetry.qa_hold_reasons) or "QA hold triggered",
                    "retryable": False,
                },
                "durationMs": int((time.time() - started) * 1000),
                "workflowKey": spec.workflow_key,
                "qaSummary": telemetry.qa_summary,
                "telemetrySummary": {
                    "profile": telemetry.profile,
                    "runKind": telemetry.run_kind,
                    "residencyMode": telemetry.residency_mode_actual,
                    "loraStrengthRequested": telemetry.lora_strength_requested,
                    "loraStrengthEffective": telemetry.lora_strength_effective,
                    "rifeBatchSizeEffective": telemetry.rife_batch_size_effective,
                    "vaeTilingEffective": telemetry.vae_tiling,
                    "renderS": round(telemetry.total_render_s, 3),
                    "finishS": round(telemetry.total_finish_s, 3),
                    "coreComputeTurnaroundS": round(getattr(telemetry, "core_compute_turnaround_s", telemetry.total_warm_request_s), 3),
                    "engineWallClockTurnaroundS": round(getattr(telemetry, "engine_wall_clock_turnaround_s", telemetry.wall_clock_request_s), 3),
                    "workerRequestTurnaroundS": round(worker_turnaround_s, 3),
                    "requestOomCount": getattr(telemetry, "request_oom_count", telemetry.oom_count),
                    "processOomCountTotal": getattr(telemetry, "process_oom_count_total", telemetry.oom_count),
                    "oomCount": telemetry.oom_count,
                },
            }

        put_verified_output(spec.output_put_url, video_bytes, spec.output_content_type)
        worker_turnaround_s = time.perf_counter() - req_perf_start
        if hasattr(telemetry, "worker_request_turnaround_s"):
            telemetry.worker_request_turnaround_s = worker_turnaround_s
        return {
            "ok": True,
            "workflowKey": spec.workflow_key,
            "outputKey": spec.output_key,
            "contentType": spec.output_content_type,
            "width": 720,
            "height": 1280,
            "frames": int(telemetry.qa_summary["frames"]),
            "fps": 24,
            "durationMs": int((time.time() - started) * 1000),
            "outputSha256": telemetry.output_sha256,
            "telemetrySummary": {
                "profile": telemetry.profile,
                "runKind": telemetry.run_kind,
                "quantization": telemetry.quantization_implementation,
                "residencyModeRequested": telemetry.residency_mode_requested,
                "residencyMode": telemetry.residency_mode_actual,
                "attentionBackendRequested": telemetry.attention_backend_requested,
                "attentionBackend": telemetry.effective_attention_backend,
                "attentionKernelObserved": telemetry.attention_kernel_observed,
                "loraStrengthRequested": telemetry.lora_strength_requested,
                "loraStrengthEffective": telemetry.lora_strength_effective,
                "loraMode": telemetry.lora_mode,
                "loraHashes": telemetry.lora_hashes,
                "vaePrecision": telemetry.vae_precision,
                "vaeTilingRequested": telemetry.vae_tiling_requested,
                "vaeTilingEffective": telemetry.vae_tiling,
                "rifeBatchSizeRequested": telemetry.rife_batch_size_requested,
                "rifeBatchSizeEffective": telemetry.rife_batch_size_effective,
                "promptCacheHit": telemetry.prompt_cache_hit,
                "renderS": round(telemetry.total_render_s, 3),
                "finishS": round(telemetry.total_finish_s, 3),
                "warmRequestS": round(telemetry.total_warm_request_s, 3),
                "coreComputeTurnaroundS": round(getattr(telemetry, "core_compute_turnaround_s", telemetry.total_warm_request_s), 3),
                "engineWallClockTurnaroundS": round(getattr(telemetry, "engine_wall_clock_turnaround_s", telemetry.wall_clock_request_s), 3),
                "workerRequestTurnaroundS": round(worker_turnaround_s, 3),
                "wallClockRequestS": round(telemetry.wall_clock_request_s, 3),
                "peakAllocatedGpuBytes": telemetry.peak_allocated_gpu_bytes,
                "requestOomCount": getattr(telemetry, "request_oom_count", telemetry.oom_count),
                "processOomCountTotal": getattr(telemetry, "process_oom_count_total", telemetry.oom_count),
                "oomCount": telemetry.oom_count,
            },
        }
    except ContractValidationError as exc:
        return {
            "ok": False,
            "error": {"code": "BAD_INPUT", "message": sanitize_error_message(str(exc)), "retryable": False},
            "durationMs": int((time.time() - started) * 1000),
        }
    except StorageError as exc:
        return {
            "ok": False,
            "error": {"code": exc.code, "message": exc.message, "retryable": exc.retryable},
            "durationMs": int((time.time() - started) * 1000),
        }
    except FastPreviewWorkerError as exc:
        return {
            "ok": False,
            "error": {"code": exc.code, "message": exc.message, "retryable": exc.retryable},
            "durationMs": int((time.time() - started) * 1000),
        }
    except ValueError as exc:
        return {
            "ok": False,
            "error": {"code": "PREVIEW_REJECTED", "message": sanitize_error_message(str(exc)), "retryable": False},
            "durationMs": int((time.time() - started) * 1000),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "error": {
                "code": "INTERNAL",
                "message": sanitize_error_message(f"{type(exc).__name__}: {exc}"),
                "retryable": True,
            },
            "durationMs": int((time.time() - started) * 1000),
        }


if __name__ == "__main__":
    import runpod

    runpod.serverless.start({"handler": handle_fast_preview_job})

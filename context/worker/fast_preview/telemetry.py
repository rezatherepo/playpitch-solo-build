"""Synchronized CUDA + wall-clock telemetry framework and CSV/JSON benchmark exporters.

Priority 3A.1 guarantees:
  - Strictly separates exclusive stage durations from inclusive totals (no double counting).
  - Distinguishes process cold start, first render, first profile use, and genuine warm repeat.
  - Reports requested vs effective LoRA strengths, residency, VAE precision, VAE tiling,
    RIFE batch size, and requested attention policy vs observed attention kernel.
  - Preserves ALL FP8 fallback events across all layers/steps and actual converted TorchAO counts.
  - Supports exporting failed initialization/run attempts plus full `--audit-input` artifact sets:
    `before_frames.csv`, `after_frames.csv`, `before_qa.json`, `after_qa.json`,
    `motion_diagnostics.csv`, `telemetry.json`, `steps.csv`, `runs.csv`.
"""

from __future__ import annotations

from contextlib import contextmanager
import csv
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import platform
import subprocess
import time
from typing import Any, Iterator

import torch


@dataclass
class TimedMeasurement:
    wall_s: float = 0.0
    gpu_ms: float | None = None


@contextmanager
def synchronized_timer(device: torch.device | str | None = None) -> Iterator[TimedMeasurement]:
    """Measure both wall-clock seconds and synchronized CUDA event milliseconds separately."""
    result = TimedMeasurement()
    dev = torch.device(device) if device is not None else torch.device("cpu")
    use_cuda = dev.type == "cuda" and torch.cuda.is_available()

    if use_cuda:
        torch.cuda.synchronize(dev)
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()
    t0 = time.perf_counter()
    try:
        yield result
    finally:
        if use_cuda:
            ev_end.record()
            torch.cuda.synchronize(dev)
            result.gpu_ms = float(ev_start.elapsed_time(ev_end))
        result.wall_s = time.perf_counter() - t0


def _query_nvidia_driver() -> str | None:
    if not torch.cuda.is_available():
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        line = out.decode("utf-8", errors="replace").strip().splitlines()
        return line[0].strip() if line else None
    except Exception:
        return None


def _pkg_version(name: str) -> str | None:
    try:
        mod = __import__(name)
        return str(getattr(mod, "__version__", "unknown"))
    except Exception:
        return None


def collect_environment_metadata(device: torch.device | str = "cuda") -> dict[str, Any]:
    dev = torch.device(device)
    has_cuda = dev.type == "cuda" and torch.cuda.is_available()
    gpu_model = torch.cuda.get_device_name(dev) if has_cuda else "CPU"
    gpu_memory_bytes = int(torch.cuda.get_device_properties(dev).total_memory) if has_cuda else 0
    capability = (
        f"sm_{torch.cuda.get_device_capability(dev)[0]}{torch.cuda.get_device_capability(dev)[1]}"
        if has_cuda
        else None
    )
    return {
        "gpu_model": gpu_model,
        "gpu_memory_bytes": gpu_memory_bytes,
        "gpu_compute_capability": capability,
        "gpu_driver": _query_nvidia_driver(),
        "cuda_version": torch.version.cuda if has_cuda else None,
        "pytorch_version": torch.__version__,
        "torchao_version": _pkg_version("torchao"),
        "diffusers_version": _pkg_version("diffusers"),
        "transformers_version": _pkg_version("transformers"),
        "safetensors_version": _pkg_version("safetensors"),
        "opencv_version": _pkg_version("cv2"),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }


@dataclass
class RunTelemetry:
    # Identity & classification of the run
    run_id: str
    profile: str
    conditioning_mode: str
    is_warm_request: bool

    # Hardware & runtime
    environment: dict[str, Any]

    # Model, quantization & adapter provenance
    model_hashes: dict[str, str]
    quantization_implementation: str
    quantization_source: str
    actual_tensor_dtypes: dict[str, Any]
    effective_attention_backend: str
    actual_compute_precision: dict[str, Any]
    lora_hashes: dict[str, str]
    lora_strengths: dict[str, float]
    lora_mode: dict[str, str]

    # Generation config & inputs
    seed: int
    prompt: str
    negative_prompt: str | None
    prompt_cache_hit: bool
    input_image_sha256: str
    initial_noise_sha256: str
    native_width: int
    native_height: int
    native_frames: int
    step_count: int
    expert_split: int
    sigma_schedule: list[float]
    vae_precision: str
    vae_tiling: bool
    residency_mode_requested: str
    residency_mode_actual: str

    # Separated exclusive stage timings & inclusive totals (seconds)
    cold_init_s: float
    setup_s: float
    setup_breakdown_s: dict[str, float]
    reference_conditioning_s: float  # EXCLUSIVE of prompt_encode_s and vae_encode_s
    vae_encode_s: float              # EXCLUSIVE VAE encode duration
    model_transfer_s: float
    transfer_breakdown_s: dict[str, float]
    per_step_denoise: list[dict[str, Any]]
    high_expert_s: float
    low_expert_s: float
    vae_decode_s: float
    rife_s: float
    upscale_s: float
    encode_mux_s: float
    verify_decode_s: float
    qa_s: float
    diagnostics_s: float
    total_render_s: float            # INCLUSIVE render phase (prompt + conditioning + denoise + VAE decode)
    total_finish_s: float            # INCLUSIVE finishing + verify decode + QA phase
    total_warm_request_s: float      # INCLUSIVE render + finish (excludes cold init & optional diagnostics)
    wall_clock_request_s: float      # COMPLETE request turnaround (init if lazy + render + finish + diagnostics)

    # Memory & resilience
    peak_allocated_gpu_bytes: int
    peak_reserved_gpu_bytes: int
    fallback_history: list[dict[str, Any]]
    oom_count: int

    # Output & QA results
    rgb_sha256: str | None
    output_sha256: str
    qa_decision: str
    qa_hold_reasons: list[str]
    qa_summary: dict[str, Any]

    # Priority 3A.1 / 3A.2 detailed fields (with defaults for clean construction)
    status: str = "ok"
    error: str | None = None
    run_kind: str = "process_cold_first_render"  # process_cold_first_render | first_profile_use | warm_repeat
    attention_backend_requested: str = "flash_or_mem_efficient"
    attention_kernel_observed: str = "unknown_uninstrumented_sdpa"
    lora_strength_requested: float = 1.0
    lora_strength_effective: dict[str, float] = field(default_factory=dict)
    vae_precision_requested: str = "fp32"
    vae_tiling_requested: str = "auto_on_oom"
    rife_batch_size_requested: int = 8
    rife_batch_size_effective: int = 8
    prompt_encode_s: float = 0.0
    conditioning_total_inclusive_s: float = 0.0
    vae_transfer_s: float = 0.0
    input_qa_s: float = 0.0
    # Three independently defined turnaround measurements (seconds):
    #   1. core_compute_turnaround_s: render + finish + mandatory delivery QA
    #   2. engine_wall_clock_turnaround_s: complete engine turnaround incl. lazy init & diagnostics (SLA metric)
    #   3. worker_request_turnaround_s: full worker request incl. validation, input download & output PUT
    core_compute_turnaround_s: float = 0.0
    engine_wall_clock_turnaround_s: float = 0.0
    worker_request_turnaround_s: float | None = None
    # Separated cold construction / verification / loading timings (seconds)
    cold_construct_s: float = 0.0
    manifest_verify_s: float = 0.0
    provenance_verify_s: float = 0.0
    prequantized_load_s: float = 0.0
    # Separated per-request vs cumulative process counters
    request_oom_count: int = 0
    process_oom_count_total: int = 0
    request_fallback_history: list[dict[str, Any]] = field(default_factory=list)
    process_fallback_history_total: list[dict[str, Any]] = field(default_factory=list)
    process_model_transfer_s_total: float = 0.0
    fp8_fallback_events: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    torchao_converted_layers: dict[str, int] = field(default_factory=dict)
    benchmark_eligible: bool = True
    benchmark_disqualification_reasons: list[str] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    vae_numerical: dict[str, Any] = field(default_factory=dict)
    vae_precision_observation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def export_run_json(record: RunTelemetry | dict[str, Any], output_path: Path) -> Path:
    payload = record.to_dict() if isinstance(record, RunTelemetry) else record
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    return output_path


def export_qa_json(qa_summary: dict[str, Any], qa_rows: list[dict[str, Any]], output_path: Path) -> Path:
    payload = {
        "summary": qa_summary,
        "frames_count": len(qa_rows),
        "frames": qa_rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    return output_path


RUN_CSV_COLUMNS = [
    "run_id",
    "status",
    "error",
    "profile",
    "conditioning_mode",
    "run_kind",
    "is_warm_request",
    "gpu_model",
    "gpu_driver",
    "cuda_version",
    "pytorch_version",
    "quantization_implementation",
    "quantization_source",
    "attention_backend_requested",
    "effective_attention_backend",
    "attention_kernel_observed",
    "residency_mode_requested",
    "residency_mode_actual",
    "lora_strength_requested",
    "lora_strength_effective_high",
    "lora_strength_effective_low",
    "lora_mode_high",
    "lora_mode_low",
    "lora_hash_high",
    "lora_hash_low",
    "vae_precision_requested",
    "vae_precision",
    "vae_encode_input_dtype",
    "vae_decode_input_dtype",
    "vae_tiling_requested",
    "vae_tiling",
    "rife_batch_size_requested",
    "rife_batch_size_effective",
    "seed",
    "native_width",
    "native_height",
    "native_frames",
    "step_count",
    "expert_split",
    "prompt_cache_hit",
    "cold_construct_s",
    "manifest_verify_s",
    "provenance_verify_s",
    "prequantized_load_s",
    "cold_init_s",
    "setup_s",
    "prompt_encode_s",
    "vae_encode_s",
    "reference_conditioning_s",
    "conditioning_total_inclusive_s",
    "model_transfer_s",
    "process_model_transfer_s_total",
    "vae_transfer_s",
    "high_expert_s",
    "low_expert_s",
    "vae_decode_s",
    "rife_s",
    "upscale_s",
    "encode_mux_s",
    "verify_decode_s",
    "input_qa_s",
    "qa_s",
    "diagnostics_s",
    "total_render_s",
    "total_finish_s",
    "total_warm_request_s",
    "core_compute_turnaround_s",
    "engine_wall_clock_turnaround_s",
    "worker_request_turnaround_s",
    "wall_clock_request_s",
    "peak_allocated_gpu_bytes",
    "peak_reserved_gpu_bytes",
    "oom_count",
    "request_oom_count",
    "process_oom_count_total",
    "fallback_count",
    "request_fallback_count",
    "process_fallback_count_total",
    "fp8_fallback_event_count",
    "torchao_converted_high",
    "torchao_converted_low",
    "qa_decision",
    "qa_hold_reasons",
    "benchmark_eligible",
    "benchmark_disqualification_reasons",
    "identity_mean",
    "identity_median",
    "identity_min",
    "identity_p05",
    "identity_min_frame",
    "nose_offset_p95_minus_p05",
    "mean_abs_luma_step",
    "is_static_video_candidate",
    "input_image_sha256",
    "initial_noise_sha256",
    "rgb_sha256",
    "output_sha256",
]


def _run_to_csv_row(rec: RunTelemetry | dict[str, Any]) -> dict[str, Any]:
    if isinstance(rec, dict):
        # Support failed run attempt records directly
        env = rec.get("environment") or {}
        return {
            "run_id": rec.get("run_id"),
            "status": rec.get("status", "failed"),
            "error": rec.get("error"),
            "profile": rec.get("profile"),
            "conditioning_mode": rec.get("conditioning_mode"),
            "run_kind": rec.get("run_kind"),
            "is_warm_request": rec.get("is_warm_request", False),
            "gpu_model": env.get("gpu_model"),
            "gpu_driver": env.get("gpu_driver"),
            "cuda_version": env.get("cuda_version"),
            "pytorch_version": env.get("pytorch_version"),
            "wall_clock_request_s": round(float(rec.get("wall_clock_request_s", 0.0)), 6),
            "qa_decision": "FAILED",
            "benchmark_eligible": False,
            "benchmark_disqualification_reasons": "run_failed",
        }

    env = rec.environment or {}
    id_diag = (rec.diagnostics or {}).get("identity", {})
    mot_diag = (rec.diagnostics or {}).get("motion", {})
    vae_obs = rec.vae_precision_observation or {}
    fb_event_count = sum(len(v) for v in (rec.fp8_fallback_events or {}).values())
    eff_lora = rec.lora_strength_effective or rec.lora_strengths or {}
    return {
        "run_id": rec.run_id,
        "status": rec.status,
        "error": rec.error or "",
        "profile": rec.profile,
        "conditioning_mode": rec.conditioning_mode,
        "run_kind": rec.run_kind,
        "is_warm_request": rec.is_warm_request,
        "gpu_model": env.get("gpu_model"),
        "gpu_driver": env.get("gpu_driver"),
        "cuda_version": env.get("cuda_version"),
        "pytorch_version": env.get("pytorch_version"),
        "quantization_implementation": rec.quantization_implementation,
        "quantization_source": rec.quantization_source,
        "attention_backend_requested": rec.attention_backend_requested,
        "effective_attention_backend": rec.effective_attention_backend,
        "attention_kernel_observed": rec.attention_kernel_observed,
        "residency_mode_requested": rec.residency_mode_requested,
        "residency_mode_actual": rec.residency_mode_actual,
        "lora_strength_requested": rec.lora_strength_requested,
        "lora_strength_effective_high": eff_lora.get("high"),
        "lora_strength_effective_low": eff_lora.get("low"),
        "lora_mode_high": (rec.lora_mode or {}).get("high"),
        "lora_mode_low": (rec.lora_mode or {}).get("low"),
        "lora_hash_high": (rec.lora_hashes or {}).get("high"),
        "lora_hash_low": (rec.lora_hashes or {}).get("low"),
        "vae_precision_requested": rec.vae_precision_requested,
        "vae_precision": rec.vae_precision,
        "vae_encode_input_dtype": vae_obs.get("encode_input_dtype"),
        "vae_decode_input_dtype": vae_obs.get("decode_input_dtype"),
        "vae_tiling_requested": rec.vae_tiling_requested,
        "vae_tiling": rec.vae_tiling,
        "rife_batch_size_requested": rec.rife_batch_size_requested,
        "rife_batch_size_effective": rec.rife_batch_size_effective,
        "seed": rec.seed,
        "native_width": rec.native_width,
        "native_height": rec.native_height,
        "native_frames": rec.native_frames,
        "step_count": rec.step_count,
        "expert_split": rec.expert_split,
        "prompt_cache_hit": rec.prompt_cache_hit,
        "cold_construct_s": round(rec.cold_construct_s, 6),
        "manifest_verify_s": round(rec.manifest_verify_s, 6),
        "provenance_verify_s": round(rec.provenance_verify_s, 6),
        "prequantized_load_s": round(rec.prequantized_load_s, 6),
        "cold_init_s": round(rec.cold_init_s, 6),
        "setup_s": round(rec.setup_s, 6),
        "prompt_encode_s": round(rec.prompt_encode_s, 6),
        "vae_encode_s": round(rec.vae_encode_s, 6),
        "reference_conditioning_s": round(rec.reference_conditioning_s, 6),
        "conditioning_total_inclusive_s": round(rec.conditioning_total_inclusive_s, 6),
        "model_transfer_s": round(rec.model_transfer_s, 6),
        "process_model_transfer_s_total": round(rec.process_model_transfer_s_total, 6),
        "vae_transfer_s": round(rec.vae_transfer_s, 6),
        "high_expert_s": round(rec.high_expert_s, 6),
        "low_expert_s": round(rec.low_expert_s, 6),
        "vae_decode_s": round(rec.vae_decode_s, 6),
        "rife_s": round(rec.rife_s, 6),
        "upscale_s": round(rec.upscale_s, 6),
        "encode_mux_s": round(rec.encode_mux_s, 6),
        "verify_decode_s": round(rec.verify_decode_s, 6),
        "input_qa_s": round(rec.input_qa_s, 6),
        "qa_s": round(rec.qa_s, 6),
        "diagnostics_s": round(rec.diagnostics_s, 6),
        "total_render_s": round(rec.total_render_s, 6),
        "total_finish_s": round(rec.total_finish_s, 6),
        "total_warm_request_s": round(rec.total_warm_request_s, 6),
        "core_compute_turnaround_s": round(rec.core_compute_turnaround_s, 6),
        "engine_wall_clock_turnaround_s": round(rec.engine_wall_clock_turnaround_s, 6),
        "worker_request_turnaround_s": (
            round(rec.worker_request_turnaround_s, 6) if rec.worker_request_turnaround_s is not None else None
        ),
        "wall_clock_request_s": round(rec.wall_clock_request_s, 6),
        "peak_allocated_gpu_bytes": rec.peak_allocated_gpu_bytes,
        "peak_reserved_gpu_bytes": rec.peak_reserved_gpu_bytes,
        "oom_count": rec.oom_count,
        "request_oom_count": rec.request_oom_count,
        "process_oom_count_total": rec.process_oom_count_total,
        "fallback_count": len(rec.fallback_history),
        "request_fallback_count": len(rec.request_fallback_history),
        "process_fallback_count_total": len(rec.process_fallback_history_total),
        "fp8_fallback_event_count": fb_event_count,
        "torchao_converted_high": (rec.torchao_converted_layers or {}).get("high", 0),
        "torchao_converted_low": (rec.torchao_converted_layers or {}).get("low", 0),
        "qa_decision": rec.qa_decision,
        "qa_hold_reasons": "|".join(rec.qa_hold_reasons),
        "benchmark_eligible": rec.benchmark_eligible,
        "benchmark_disqualification_reasons": "|".join(rec.benchmark_disqualification_reasons),
        "identity_mean": id_diag.get("mean"),
        "identity_median": id_diag.get("median"),
        "identity_min": id_diag.get("minimum"),
        "identity_p05": id_diag.get("p05"),
        "identity_min_frame": id_diag.get("min_frame_index"),
        "nose_offset_p95_minus_p05": mot_diag.get("nose_offset_p95_minus_p05"),
        "mean_abs_luma_step": mot_diag.get("mean_abs_luma_step"),
        "is_static_video_candidate": mot_diag.get("is_static_video_candidate"),
        "input_image_sha256": rec.input_image_sha256,
        "initial_noise_sha256": rec.initial_noise_sha256,
        "rgb_sha256": rec.rgb_sha256 or "",
        "output_sha256": rec.output_sha256,
    }


def export_runs_csv(records: list[RunTelemetry | dict[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=RUN_CSV_COLUMNS)
        writer.writeheader()
        for rec in records:
            writer.writerow(_run_to_csv_row(rec))
    return output_path


def export_steps_csv(records: list[RunTelemetry | dict[str, Any]], output_path: Path) -> Path:
    cols = ["run_id", "profile", "step", "expert", "sigma", "next_sigma", "step_s", "gpu_ms", "conditioning_variant"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for rec in records:
            if isinstance(rec, dict):
                continue
            for step in rec.per_step_denoise:
                writer.writerow(
                    {
                        "run_id": rec.run_id,
                        "profile": rec.profile,
                        "step": step["step"],
                        "expert": step["expert"],
                        "sigma": step["sigma"],
                        "next_sigma": step["next_sigma"],
                        "step_s": step["step_s"],
                        "gpu_ms": step.get("gpu_ms"),
                        "conditioning_variant": step.get("conditioning_variant"),
                    }
                )
    return output_path


def export_frames_csv(
    run_id: str,
    profile: str,
    qa_rows: list[dict[str, Any]],
    motion_rows: list[dict[str, Any]] | None,
    output_path: Path,
) -> Path:
    cols = [
        "run_id",
        "profile",
        "frame",
        "pts",
        "L",
        "patch_L",
        "holdout_L",
        "faces",
        "detection",
        "cosine",
        "eye_match",
        "duplicate",
        "mean_abs_luma_step",
        "dx_eye",
        "dy_eye",
        "nose_offset",
        "face_laplacian_var",
    ]
    mot_by_frame = {int(r["frame"]): r for r in (motion_rows or [])}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for row in qa_rows:
            idx = int(row["frame"])
            mot = mot_by_frame.get(idx, {})
            writer.writerow(
                {
                    "run_id": run_id,
                    "profile": profile,
                    "frame": idx,
                    "pts": row.get("pts"),
                    "L": row.get("L"),
                    "patch_L": row.get("patch_L"),
                    "holdout_L": row.get("holdout_L"),
                    "faces": row.get("faces"),
                    "detection": row.get("detection"),
                    "cosine": row.get("cosine"),
                    "eye_match": row.get("eye_match"),
                    "duplicate": row.get("duplicate"),
                    "mean_abs_luma_step": mot.get("mean_abs_luma_step"),
                    "dx_eye": mot.get("dx_eye"),
                    "dy_eye": mot.get("dy_eye"),
                    "nose_offset": mot.get("nose_offset"),
                    "face_laplacian_var": mot.get("face_laplacian_var"),
                }
            )
    return output_path


def export_motion_diagnostics_csv(
    run_id: str,
    profile: str,
    motion_rows: list[dict[str, Any]] | None,
    output_path: Path,
) -> Path:
    cols = [
        "run_id",
        "profile",
        "frame",
        "mean_abs_luma_step",
        "dx_eye",
        "dy_eye",
        "nose_offset",
        "face_laplacian_var",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for r in (motion_rows or []):
            writer.writerow(
                {
                    "run_id": run_id,
                    "profile": profile,
                    "frame": int(r["frame"]),
                    "mean_abs_luma_step": r.get("mean_abs_luma_step"),
                    "dx_eye": r.get("dx_eye"),
                    "dy_eye": r.get("dy_eye"),
                    "nose_offset": r.get("nose_offset"),
                    "face_laplacian_var": r.get("face_laplacian_var"),
                }
            )
    return output_path

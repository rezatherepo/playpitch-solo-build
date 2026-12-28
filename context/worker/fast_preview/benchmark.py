"""Phase 3B live GPU benchmark and offline pre-quantization CLI for PlayPitch Priority 3A.1.

Priority 3A.1 fixes:
  - Fixed `argparse` positional `profiles` bug (`nargs="*"` without broken `default=["p4"]` + `choices`).
  - Supports `--build-prequantized` cleanly with zero positional profiles and optional `--reference`
    writing to a separate writable staging directory while keeping `--weights` read-only.
  - Enforces externally pinned manifest digest (`--prequantized-manifest-sha256` / env) and
    optional one-time verified `--staging-receipt`.
  - Records failed initialization and failed benchmark attempts explicitly, flushing partial
    successful outputs (`runs.csv`, `steps.csv`, `summary.json`) incrementally after every run.
  - When `--audit-input` is enabled, exports all 8 required files per run:
    `before_frames.csv`, `after_frames.csv`, `before_qa.json`, `after_qa.json`,
    `motion_diagnostics.csv`, `telemetry.json`, `steps.csv`, `runs.csv`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image

from .denoiser import AttentionBackend
from .engine import EngineConfig, FastPreviewEngine, build_prequantized_fp8_artifacts
from .fp8_linear import ComputeExecutionMode, FP8Granularity
from .manifests import sha256_file, verify_reference_portrait
from .profiles import (
    DEFAULT_FRAMES,
    DEFAULT_LORA_STRENGTH,
    DEFAULT_SEED,
    DEFAULT_WIDTH,
    FAST_PREVIEW_PROFILES,
    SUPPORTED_SIZES,
)
from .residency import ExecutionMode
from .telemetry import (
    RunTelemetry,
    collect_environment_metadata,
    export_frames_csv,
    export_motion_diagnostics_csv,
    export_qa_json,
    export_run_json,
    export_runs_csv,
    export_steps_csv,
)


class BenchmarkInvalidResultError(RuntimeError):
    """Raised under `--stop-on-invalid` when a benchmark run is disqualified."""

    def __init__(self, run_id: str, reasons: list[str]) -> None:
        self.run_id = run_id
        self.reasons = list(reasons)
        super().__init__(f"Benchmark run {run_id!r} disqualified ({', '.join(reasons)}); stopping immediately.")


def _flush_suite_outputs(
    output_dir: Path,
    *,
    ref_sha: str | None,
    init_report: dict[str, Any],
    records: list[RunTelemetry | dict[str, Any]],
    stopped_early_reason: str | None = None,
) -> None:
    export_runs_csv(records, output_dir / "runs.csv")
    export_steps_csv(records, output_dir / "steps.csv")
    summary_payload: dict[str, Any] = {
        "schema_version": 2,
        "reference_sha256": ref_sha,
        "cold_init": init_report,
        "completed_runs": sum(1 for r in records if isinstance(r, RunTelemetry) and r.status == "ok"),
        "eligible_runs": sum(1 for r in records if isinstance(r, RunTelemetry) and r.benchmark_eligible),
        "disqualified_runs": sum(1 for r in records if isinstance(r, RunTelemetry) and not r.benchmark_eligible),
        "failed_runs": sum(1 for r in records if isinstance(r, dict) or r.status != "ok"),
        "stopped_early_reason": stopped_early_reason,
        "runs": [r.to_dict() if isinstance(r, RunTelemetry) else r for r in records],
    }
    export_run_json(summary_payload, output_dir / "summary.json")


def run_benchmark_suite(
    args: argparse.Namespace,
    *,
    engine_factory: Callable[[EngineConfig], FastPreviewEngine] | None = None,
) -> Path:
    os.umask(0o077)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    ref_sha: str | None = None
    ref_rgb: np.ndarray | None = None
    if args.reference:
        ref_path = Path(args.reference)
        ref_sha = verify_reference_portrait(ref_path)
        ref_rgb = np.array(Image.open(ref_path).convert("RGB"))

    if args.build_prequantized:
        manifest_path = build_prequantized_fp8_artifacts(
            weights_dir=Path(args.weights),
            output_dir=Path(args.build_prequantized),
            granularity=FP8Granularity(args.fp8_granularity),
            merge_lightx2v=not args.no_lora_merge,
            lora_strength=float(args.lora_strength),
            staging_receipt=Path(args.staging_receipt) if args.staging_receipt else None,
            staging_receipt_sha256=args.staging_receipt_sha256,
        )
        m_sha = sha256_file(manifest_path)
        receipt = {
            "status": "ok",
            "manifest_path": str(manifest_path),
            "manifest_sha256": m_sha,
            "reference_sha256": ref_sha,
            "granularity": args.fp8_granularity,
            "lora_merged": not args.no_lora_merge,
            "lora_strength": float(args.lora_strength) if not args.no_lora_merge else 0.0,
        }
        export_run_json(receipt, output_dir / "prequantized_build.json")
        print(f"Built pre-quantized FP8 manifest: {manifest_path}", flush=True)
        print(f"Pinned manifest SHA-256: {m_sha}", flush=True)
        return manifest_path

    if ref_rgb is None or ref_sha is None:
        raise ValueError("--reference is required when running benchmark profiles")

    cfg = EngineConfig(
        weights_dir=Path(args.weights),
        preview_assets_dir=Path(args.assets),
        device=args.device,
        fp8_source=args.fp8_source,
        fp8_backend=args.fp8_backend,
        fp8_granularity=FP8Granularity(args.fp8_granularity),
        fp8_execution_mode=ComputeExecutionMode(args.fp8_execution_mode),
        fp8_use_fast_accum=args.fast_accum,
        lora_merge_before_quant=not args.no_lora_merge,
        merged_lora_strength=float(args.lora_strength),
        prequantized_manifest=Path(args.prequantized_manifest) if args.prequantized_manifest else None,
        prequantized_manifest_sha256=args.prequantized_manifest_sha256,
        staging_receipt=Path(args.staging_receipt) if args.staging_receipt else None,
        staging_receipt_sha256=args.staging_receipt_sha256,
        verify_official_weights_on_init=True,
        execution_mode=ExecutionMode(args.execution_mode),
        vae_precision=args.vae_precision,
        vae_tiling=args.vae_tiling,
        vae_residency=args.vae_residency,
        attention_backend=AttentionBackend(args.attention_backend),
        compile_mode=args.compile_mode,
        rife_batch_size=args.rife_batch_size,
        direct_gpu_handoff=not args.cpu_rgb_handoff,
        compute_rgb_hash=bool(args.audit_input or args.compute_rgb_hash),
        warmup_on_init=False,
        enable_diagnostics=True,
    )

    all_records: list[RunTelemetry | dict[str, Any]] = []
    init_t0 = time.perf_counter()
    engine: FastPreviewEngine | None = None
    try:
        engine = engine_factory(cfg) if engine_factory is not None else FastPreviewEngine(cfg)
        init_report = engine.initialize(warmup_experts=not args.lazy_experts)
        export_run_json(init_report, output_dir / "cold_init.json")
        print("Cold init complete:", json.dumps(init_report.get("setup_breakdown_s", {})), flush=True)
    except Exception as exc:
        init_report = {
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "cold_init_s": time.perf_counter() - init_t0,
            "environment": collect_environment_metadata(args.device),
        }
        export_run_json(init_report, output_dir / "cold_init.json")
        _flush_suite_outputs(output_dir, ref_sha=ref_sha, init_report=init_report, records=all_records)
        if engine is not None:
            engine.shutdown()
        raise

    width = int(args.width)
    height = SUPPORTED_SIZES[width]
    first_failure: Exception | None = None
    stopped_early_reason: str | None = None

    try:
        for profile_name in args.profiles:
            total_iters = 1 + max(0, int(args.warm_runs))
            for iteration in range(total_iters):
                tag = "first_pass" if iteration == 0 else f"warm_{iteration:02d}"
                run_id = f"{profile_name}_{args.fp8_source}_{args.execution_mode}_{tag}"
                run_dir = output_dir / run_id
                run_t0 = time.perf_counter()
                try:
                    video_bytes, telemetry, raw = engine.render(
                        reference_rgb=ref_rgb,
                        reference_sha256=ref_sha,
                        profile_name=profile_name,
                        width=width,
                        height=height,
                        frames=int(args.frames),
                        seed=int(args.seed),
                        lora_strength=float(args.lora_strength),
                        vae_tiling=args.vae_tiling,
                        rife_batch_size=int(args.rife_batch_size),
                        allow_experimental_conditioning=bool(args.allow_experimental),
                        audit_input=bool(args.audit_input),
                        run_diagnostics=True,
                        enforce_p2_controls=True,
                        run_id=run_id,
                    )
                    run_dir.mkdir(parents=True, exist_ok=True)
                    (run_dir / "preview.mp4").write_bytes(video_bytes)
                    export_run_json(telemetry, run_dir / "telemetry.json")
                    export_frames_csv(
                        run_id,
                        profile_name,
                        raw["finish_report"]["after_rows"],
                        raw["motion_rows"],
                        run_dir / "after_frames.csv",
                    )
                    export_qa_json(
                        raw["finish_report"]["after"],
                        raw["finish_report"]["after_rows"],
                        run_dir / "after_qa.json",
                    )
                    export_motion_diagnostics_csv(
                        run_id,
                        profile_name,
                        raw["motion_rows"],
                        run_dir / "motion_diagnostics.csv",
                    )
                    export_steps_csv([telemetry], run_dir / "steps.csv")
                    export_runs_csv([telemetry], run_dir / "runs.csv")

                    if args.audit_input and "before" in raw["finish_report"]:
                        export_frames_csv(
                            run_id,
                            profile_name,
                            raw["finish_report"]["before_rows"],
                            None,
                            run_dir / "before_frames.csv",
                        )
                        export_qa_json(
                            raw["finish_report"]["before"],
                            raw["finish_report"]["before_rows"],
                            run_dir / "before_qa.json",
                        )

                    all_records.append(telemetry)
                    print(
                        f"[{run_id}] kind={telemetry.run_kind} decision={telemetry.qa_decision} "
                        f"eligible={telemetry.benchmark_eligible} "
                        f"disq={telemetry.benchmark_disqualification_reasons} "
                        f"core={telemetry.core_compute_turnaround_s:.3f}s "
                        f"engine_wall={telemetry.engine_wall_clock_turnaround_s:.3f}s "
                        f"transfer={telemetry.model_transfer_s:.3f}s "
                        f"peak_alloc_GiB={telemetry.peak_allocated_gpu_bytes / (1024**3):.2f}",
                        flush=True,
                    )
                    if args.stop_on_invalid and not telemetry.benchmark_eligible:
                        stopped_early_reason = (
                            f"invalid_result:{run_id}:{','.join(telemetry.benchmark_disqualification_reasons)}"
                        )
                        first_failure = BenchmarkInvalidResultError(run_id, telemetry.benchmark_disqualification_reasons)
                        _flush_suite_outputs(
                            output_dir,
                            ref_sha=ref_sha,
                            init_report=init_report,
                            records=all_records,
                            stopped_early_reason=stopped_early_reason,
                        )
                        break
                except Exception as exc:
                    run_dir.mkdir(parents=True, exist_ok=True)
                    failed_record = {
                        "run_id": run_id,
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                        "profile": profile_name,
                        "conditioning_mode": FAST_PREVIEW_PROFILES[profile_name].conditioning_mode.value,
                        "run_kind": tag,
                        "is_warm_request": False,
                        "environment": engine.environment,
                        "wall_clock_request_s": time.perf_counter() - run_t0,
                        "qa_decision": "FAILED",
                        "benchmark_eligible": False,
                    }
                    export_run_json(failed_record, run_dir / "telemetry.json")
                    export_runs_csv([failed_record], run_dir / "runs.csv")
                    all_records.append(failed_record)
                    if first_failure is None:
                        first_failure = exc
                    print(f"[{run_id}] FAILED: {failed_record['error']}", flush=True)
                    _flush_suite_outputs(
                        output_dir,
                        ref_sha=ref_sha,
                        init_report=init_report,
                        records=all_records,
                        stopped_early_reason=f"run_failed:{run_id}",
                    )
                    if args.stop_on_invalid or not args.continue_on_error:
                        break
                finally:
                    _flush_suite_outputs(
                        output_dir,
                        ref_sha=ref_sha,
                        init_report=init_report,
                        records=all_records,
                        stopped_early_reason=stopped_early_reason,
                    )
            if first_failure is not None and (args.stop_on_invalid or not args.continue_on_error):
                break
    finally:
        engine.shutdown()

    _flush_suite_outputs(
        output_dir,
        ref_sha=ref_sha,
        init_report=init_report,
        records=all_records,
        stopped_early_reason=stopped_early_reason,
    )
    print("Benchmark suite exported to:", output_dir, flush=True)
    if first_failure is not None and (args.stop_on_invalid or not args.continue_on_error):
        raise first_failure
    return output_dir


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--reference",
        default=None,
        help="Path to PlayPitch-P2-reference.png (SHA-256 verified; required unless --build-prequantized)",
    )
    p.add_argument("--weights", default="/opt/wan-weights", help="Read-only offline Wan 2.2 staged weights directory")
    p.add_argument("--assets", default="/opt/preview-models", help="Read-only offline RIFE/YuNet/SFace directory")
    p.add_argument("--output", required=True, help="Fresh private output directory for benchmark logs and artifacts")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument(
        "--fp8-source",
        default="official_diffusers_quantize",
        choices=["official_diffusers_quantize", "comfy_fp8_scaled", "prequantized_safetensors", "bf16_baseline"],
    )
    p.add_argument("--fp8-backend", default="scaled_fp8_linear", choices=["scaled_fp8_linear", "torchao"])
    p.add_argument("--fp8-granularity", default="per_row", choices=["per_row", "per_tensor"])
    p.add_argument(
        "--fp8-execution-mode",
        default=ComputeExecutionMode.FP8_NATIVE_ROWWISE.value,
        choices=[m.value for m in ComputeExecutionMode],
    )
    p.add_argument("--fast-accum", action="store_true", help="Enable Hopper fast_accum on _scaled_mm")
    p.add_argument("--no-lora-merge", action="store_true", help="Use cached runtime LoRA hooks instead of pre-merging")
    p.add_argument("--lora-strength", type=float, default=DEFAULT_LORA_STRENGTH, help="Requested LightX2V LoRA strength [0.0..1.0]")
    p.add_argument("--prequantized-manifest", default=None, help="Path to prequantized.manifest.json")
    p.add_argument(
        "--prequantized-manifest-sha256",
        default=None,
        help="Externally pinned SHA-256 of prequantized.manifest.json (or set PP_PREQUANTIZED_MANIFEST_SHA256)",
    )
    p.add_argument(
        "--build-prequantized",
        default=None,
        help="Offline conversion output directory (separate WRITABLE staging path) and exit",
    )
    p.add_argument("--staging-receipt", default=None, help="One-time verified staging receipt JSON path")
    p.add_argument("--staging-receipt-sha256", default=None, help="Externally pinned SHA-256 of staging receipt")
    p.add_argument("--execution-mode", default="auto", choices=[m.value for m in ExecutionMode])
    p.add_argument("--vae-precision", default="fp32", choices=["fp32", "bf16"])
    p.add_argument("--vae-tiling", default="auto_on_oom", choices=["off", "on", "auto_on_oom"])
    p.add_argument("--vae-residency", default="resident", choices=["resident", "offload_cpu"])
    p.add_argument("--attention-backend", default="flash_or_mem_efficient", choices=[b.value for b in AttentionBackend])
    p.add_argument("--compile-mode", default="none", choices=["none", "default", "reduce-overhead"])
    p.add_argument("--rife-batch-size", type=int, default=8)
    p.add_argument("--cpu-rgb-handoff", action="store_true", help="Disable direct GPU uint8 RGB handoff")
    p.add_argument("--compute-rgb-hash", action="store_true", help="Force CPU RGB copy & SHA-256 even when audit-input is off")
    p.add_argument("--lazy-experts", action="store_true", help="Skip expert preload during cold init")
    p.add_argument("--width", type=int, default=DEFAULT_WIDTH, choices=list(SUPPORTED_SIZES))
    p.add_argument("--frames", type=int, default=DEFAULT_FRAMES, choices=[81, 129])
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--warm-runs", type=int, default=2, help="Number of warm repeat runs per profile")
    p.add_argument("--audit-input", action="store_true", help="Export full before/after QA & motion CSV/JSON artifacts")
    p.add_argument("--allow-experimental", action="store_true", help="Enable experimental conditioning profiles")
    p.add_argument(
        "--stop-on-invalid",
        action="store_true",
        help="Immediately export evidence and exit non-zero on the first disqualified/invalid benchmark run",
    )
    p.add_argument("--continue-on-error", action="store_true", help="Continue remaining runs after recording a run failure")
    p.add_argument(
        "profiles",
        nargs="*",
        default=None,
        help=f"Profiles to run (default: ['p4']; allowed: {', '.join(sorted(FAST_PREVIEW_PROFILES))})",
    )
    return p


def parse_and_validate_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate CLI arguments without invoking argparse's broken list-default+choices check."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not (0.0 <= float(args.lora_strength) <= 1.0):
        parser.error(f"--lora-strength must be in [0.0, 1.0], got {args.lora_strength}")
    if not (1 <= int(args.rife_batch_size) <= 16):
        parser.error(f"--rife-batch-size must be in [1, 16], got {args.rife_batch_size}")

    raw_profiles = list(args.profiles or [])
    if args.build_prequantized:
        if raw_profiles:
            parser.error("Positional profiles must not be supplied with --build-prequantized")
        args.profiles = []
        return args

    if not args.reference:
        parser.error("--reference is required unless --build-prequantized is specified")

    if not raw_profiles:
        raw_profiles = ["p4"]

    unknown = [name for name in raw_profiles if name not in FAST_PREVIEW_PROFILES]
    if unknown:
        parser.error(
            f"Unsupported profile(s): {', '.join(unknown)}; allowed: {', '.join(sorted(FAST_PREVIEW_PROFILES))}"
        )
    args.profiles = raw_profiles
    return args


if __name__ == "__main__":
    import sys

    try:
        run_benchmark_suite(parse_and_validate_args())
    except BenchmarkInvalidResultError as exc:
        print(f"STOPPED_ON_INVALID: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2) from None

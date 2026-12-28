"""Strict opt-in job input validation and engine configuration compatibility contract.

Security & Correctness invariants:
  - Whitelist-only profiles, dimensions, frame counts, execution modes, and precision flags.
  - Strict JSON type checking (rejects string booleans, bool-as-int, fractional floats for
    integer parameters, NaN/Inf, and malformed objects).
  - Storage URL validation enforces trusted host allowlist, HTTPS-only production policy,
    and private/internal IP blocking before any network request occurs.
  - Explicit compatibility check (`validate_spec_against_engine_config`) rejects conflicting
    execution_mode, vae_precision, vae_tiling, or merged LoRA strength BEFORE downloading
    input imagery or initializing heavy GPU models.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from typing import Any, Iterable

from .denoiser import AttentionBackend
from .profiles import (
    DEFAULT_FRAMES,
    DEFAULT_HEIGHT,
    DEFAULT_LORA_STRENGTH,
    DEFAULT_SEED,
    DEFAULT_WIDTH,
    FAST_PREVIEW_PROFILES,
    PROMPT_VARIANTS,
    SUPPORTED_FRAMES,
    SUPPORTED_SIZES,
    FastPreviewProfile,
    resolve_prompt,
)
from .residency import ExecutionMode
from .storage import StorageSecurityError, validate_storage_url

WORKFLOW_KEY = "wan22_fast_preview"

ALLOWED_CONFIG_KEYS = frozenset(
    {
        "profile",
        "width",
        "height",
        "frames",
        "duration_seconds",
        "seed",
        "prompt_variant",
        "execution_mode",
        "vae_precision",
        "vae_tiling",
        "attention_backend",
        "lora_strength",
        "rife_batch_size",
        "allow_experimental_conditioning",
        "audit_input",
    }
)

# Explicitly deny-listed config fields that must ALWAYS fail closed with a clear security error.
FORBIDDEN_CONFIG_KEYS = frozenset(
    {
        "model_path",
        "checkpoint_path",
        "weights_dir",
        "lora_path",
        "model_unet_high",
        "model_unet_low",
        "model_lora_high",
        "model_lora_low",
        "model_vae",
        "model_text_encoder",
        "python_code",
        "custom_code",
        "exec",
        "eval",
        "skip_qa",
        "disable_qa",
        "override_qa",
        "bypass_qa",
        "allow_hold_upload",
    }
)

DURATION_TO_FRAMES = {5: 81, 8: 129}


class ContractValidationError(ValueError):
    """Raised when a job payload violates the strict fast-preview contract."""


@dataclass(frozen=True)
class FastPreviewJobSpec:
    workflow_key: str
    reference_photo_url: str
    output_put_url: str
    output_key: str
    output_content_type: str
    profile: FastPreviewProfile
    prompt: str
    negative_prompt: str | None
    width: int
    height: int
    frames: int
    seed: int
    execution_mode: ExecutionMode
    vae_precision: str
    vae_tiling: str
    attention_backend: AttentionBackend
    lora_strength: float
    rife_batch_size: int
    allow_experimental_conditioning: bool
    audit_input: bool
    explicit_fields: frozenset[str] = field(default_factory=frozenset)


def _require_strict_str(value: Any, field_name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ContractValidationError(f"{field_name} must be a string, got {type(value).__name__}")
    stripped = value.strip()
    if not allow_empty and not stripped:
        raise ContractValidationError(f"{field_name} must be a non-empty string")
    return stripped


def _require_strict_bool(value: Any, field_name: str) -> bool:
    if type(value) is not bool:
        raise ContractValidationError(
            f"{field_name} must be a JSON boolean (true/false), got {type(value).__name__}: {value!r}"
        )
    return value


def _require_strict_int(value: Any, field_name: str) -> int:
    # Explicitly reject booleans (subclass of int in Python), strings, and floats (fractional or otherwise)
    if type(value) is not int:
        raise ContractValidationError(
            f"{field_name} must be a JSON integer, got {type(value).__name__}: {value!r}"
        )
    return value


def _require_strict_float(value: Any, field_name: str) -> float:
    if type(value) not in (int, float):
        raise ContractValidationError(
            f"{field_name} must be a finite JSON number, got {type(value).__name__}: {value!r}"
        )
    fval = float(value)
    if not math.isfinite(fval):
        raise ContractValidationError(f"{field_name} must be finite (NaN/Inf rejected), got {value!r}")
    return fval


def _validate_url(
    url: Any,
    field_name: str,
    *,
    trusted_hosts: Iterable[str] | None = None,
    allow_insecure_test_urls: bool | None = None,
) -> str:
    try:
        return validate_storage_url(
            url,
            field_name,
            trusted_hosts=trusted_hosts,
            allow_insecure_test_urls=allow_insecure_test_urls,
            resolve_dns=False,
        )
    except StorageSecurityError as exc:
        raise ContractValidationError(exc.message) from exc


def _validate_prompt_text(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ContractValidationError(f"{field_name} must be a string")
    if len(value) > 2000:
        raise ContractValidationError(f"{field_name} exceeds maximum length of 2000 characters")
    if any(ord(ch) < 32 and ch not in ("\n", "\r", "\t") for ch in value):
        raise ContractValidationError(f"{field_name} contains disallowed control characters")
    return value.strip()


def validate_fast_preview_job(
    job_input: dict[str, Any],
    *,
    allow_experimental_profiles_env: bool | None = None,
    trusted_hosts: Iterable[str] | None = None,
    allow_insecure_test_urls: bool | None = None,
) -> FastPreviewJobSpec:
    """Validate and normalize a `wan22_fast_preview` job request. Fails closed on any anomaly."""
    if not isinstance(job_input, dict):
        raise ContractValidationError("job input must be a JSON object")

    wf_key = _require_strict_str(job_input.get("workflowKey"), "workflowKey")
    if wf_key != WORKFLOW_KEY:
        raise ContractValidationError(f"Expected workflowKey={WORKFLOW_KEY!r}, got {wf_key!r}")

    inputs = job_input.get("inputs")
    if not isinstance(inputs, dict):
        raise ContractValidationError("inputs must be an object")
    photos = inputs.get("photos")
    if not isinstance(photos, list) or len(photos) != 1:
        raise ContractValidationError("Expected exactly one authorized identity photo in inputs.photos")
    photo0 = photos[0]
    if not isinstance(photo0, dict):
        raise ContractValidationError("inputs.photos[0] must be an object with url and role")
    role_raw = photo0.get("role", "identity")
    role = _require_strict_str(role_raw, "inputs.photos[0].role")
    if role != "identity":
        raise ContractValidationError(f"Unsupported photo role {role!r}; expected 'identity'")
    photo_url = _validate_url(
        photo0.get("url"),
        "inputs.photos[0].url",
        trusted_hosts=trusted_hosts,
        allow_insecure_test_urls=allow_insecure_test_urls,
    )

    output = job_input.get("output")
    if not isinstance(output, dict):
        raise ContractValidationError("output must be an object")
    put_url = _validate_url(
        output.get("putUrl"),
        "output.putUrl",
        trusted_hosts=trusted_hosts,
        allow_insecure_test_urls=allow_insecure_test_urls,
    )
    output_key = _require_strict_str(output.get("key"), "output.key")
    if ".." in output_key or output_key.startswith(("/", "\\")):
        raise ContractValidationError("output.key must be a safe relative storage key")
    content_type_raw = output.get("contentType", "video/mp4")
    content_type = _require_strict_str(content_type_raw, "output.contentType")
    if content_type != "video/mp4":
        raise ContractValidationError(f"Fast preview output must be video/mp4, got {content_type!r}")

    raw_config = job_input.get("config")
    if raw_config is None:
        config: dict[str, Any] = {}
    elif isinstance(raw_config, dict):
        config = raw_config
    else:
        raise ContractValidationError("config must be a JSON object")

    for k in config:
        if not isinstance(k, str):
            raise ContractValidationError("config keys must be strings")
        if k in FORBIDDEN_CONFIG_KEYS:
            raise ContractValidationError(f"Forbidden configuration field rejected: {k!r}")
        if k not in ALLOWED_CONFIG_KEYS:
            raise ContractValidationError(f"Unknown configuration field rejected: {k!r}")

    explicit_fields = frozenset(k for k, v in config.items() if v is not None)

    profile_name = (
        _require_strict_str(config["profile"], "config.profile")
        if "profile" in config and config["profile"] is not None
        else "p4"
    )
    if profile_name not in FAST_PREVIEW_PROFILES:
        raise ContractValidationError(
            f"Unsupported profile {profile_name!r}; allowed: {sorted(FAST_PREVIEW_PROFILES)}"
        )
    profile = FAST_PREVIEW_PROFILES[profile_name]

    if "allow_experimental_conditioning" in config and config["allow_experimental_conditioning"] is not None:
        allow_exp_req = _require_strict_bool(
            config["allow_experimental_conditioning"], "config.allow_experimental_conditioning"
        )
    else:
        allow_exp_req = False

    allow_exp_env = (
        allow_experimental_profiles_env
        if allow_experimental_profiles_env is not None
        else (os.environ.get("PP_ALLOW_EXPERIMENTAL_PROFILES") == "1")
    )
    if profile.experimental and not (allow_exp_req and allow_exp_env):
        raise ContractValidationError(
            f"Experimental profile {profile_name!r} requires both config.allow_experimental_conditioning=true "
            "and worker env PP_ALLOW_EXPERIMENTAL_PROFILES=1"
        )

    width = (
        _require_strict_int(config["width"], "config.width")
        if "width" in config and config["width"] is not None
        else DEFAULT_WIDTH
    )
    height = (
        _require_strict_int(config["height"], "config.height")
        if "height" in config and config["height"] is not None
        else SUPPORTED_SIZES.get(width, DEFAULT_HEIGHT)
    )
    if width not in SUPPORTED_SIZES or SUPPORTED_SIZES[width] != height:
        raise ContractValidationError(
            f"Unsupported vertical dimensions {width}x{height}; allowed: "
            + ", ".join(f"{w}x{h}" for w, h in SUPPORTED_SIZES.items())
        )

    has_dur = "duration_seconds" in config and config["duration_seconds"] is not None
    has_frames = "frames" in config and config["frames"] is not None
    if has_dur and has_frames:
        dur = _require_strict_int(config["duration_seconds"], "config.duration_seconds")
        frames = _require_strict_int(config["frames"], "config.frames")
        if DURATION_TO_FRAMES.get(dur) != frames:
            raise ContractValidationError(f"Conflicting duration_seconds={dur} and frames={frames}")
    elif has_dur:
        dur = _require_strict_int(config["duration_seconds"], "config.duration_seconds")
        if dur not in DURATION_TO_FRAMES:
            raise ContractValidationError(f"Unsupported duration_seconds={dur}; allowed: 5 or 8")
        frames = DURATION_TO_FRAMES[dur]
    else:
        frames = (
            _require_strict_int(config["frames"], "config.frames")
            if has_frames
            else DEFAULT_FRAMES
        )
        if frames not in SUPPORTED_FRAMES:
            raise ContractValidationError(f"Unsupported frames={frames}; allowed: {SUPPORTED_FRAMES}")

    seed = (
        _require_strict_int(config["seed"], "config.seed")
        if "seed" in config and config["seed"] is not None
        else DEFAULT_SEED
    )
    if not (0 <= seed <= 4294967295):
        raise ContractValidationError(f"seed out of uint32 range: {seed}")

    prompt_variant_raw = config.get("prompt_variant")
    prompt_variant: str | None = None
    if prompt_variant_raw is not None:
        prompt_variant = _require_strict_str(prompt_variant_raw, "config.prompt_variant")
        if prompt_variant not in PROMPT_VARIANTS:
            raise ContractValidationError(
                f"Unknown prompt_variant {prompt_variant!r}; allowed: {sorted(PROMPT_VARIANTS)}"
            )
    custom_prompt = _validate_prompt_text(job_input.get("prompt"), "prompt")
    prompt = resolve_prompt(profile, custom_prompt=custom_prompt, prompt_variant=prompt_variant)
    neg_prompt = _validate_prompt_text(job_input.get("negativePrompt"), "negativePrompt")

    exec_mode_raw = (
        _require_strict_str(config["execution_mode"], "config.execution_mode")
        if "execution_mode" in config and config["execution_mode"] is not None
        else ExecutionMode.AUTO.value
    )
    try:
        exec_mode = ExecutionMode(exec_mode_raw)
    except ValueError as exc:
        raise ContractValidationError(f"Unsupported execution_mode: {exec_mode_raw!r}") from exc

    vae_precision = (
        _require_strict_str(config["vae_precision"], "config.vae_precision")
        if "vae_precision" in config and config["vae_precision"] is not None
        else "fp32"
    )
    if vae_precision not in ("fp32", "bf16"):
        raise ContractValidationError(f"Unsupported vae_precision: {vae_precision!r}")

    vae_tiling = (
        _require_strict_str(config["vae_tiling"], "config.vae_tiling")
        if "vae_tiling" in config and config["vae_tiling"] is not None
        else "auto_on_oom"
    )
    if vae_tiling not in ("off", "on", "auto_on_oom"):
        raise ContractValidationError(f"Unsupported vae_tiling: {vae_tiling!r}")

    attn_raw = (
        _require_strict_str(config["attention_backend"], "config.attention_backend")
        if "attention_backend" in config and config["attention_backend"] is not None
        else AttentionBackend.FLASH_OR_MEM_EFFICIENT.value
    )
    try:
        attn_backend = AttentionBackend(attn_raw)
    except ValueError as exc:
        raise ContractValidationError(f"Unsupported attention_backend: {attn_raw!r}") from exc

    if "lora_strength" in config and config["lora_strength"] is not None:
        lora_strength = _require_strict_float(config["lora_strength"], "config.lora_strength")
    else:
        lora_strength = DEFAULT_LORA_STRENGTH if profile.lightning else 0.0
    if not (0.0 <= lora_strength <= 1.0):
        raise ContractValidationError(f"lora_strength must be in [0.0, 1.0], got {lora_strength}")

    if not profile.lightning and "lora_strength" in explicit_fields and lora_strength > 0.0:
        raise ContractValidationError(
            f"Profile {profile.name!r} does not use LightX2V LoRA (lightning=False), "
            f"cannot accept explicit lora_strength={lora_strength}"
        )

    rife_batch_size = (
        _require_strict_int(config["rife_batch_size"], "config.rife_batch_size")
        if "rife_batch_size" in config and config["rife_batch_size"] is not None
        else 8
    )
    if not (1 <= rife_batch_size <= 16):
        raise ContractValidationError(f"rife_batch_size must be in [1, 16], got {rife_batch_size}")

    if "audit_input" in config and config["audit_input"] is not None:
        audit_input = _require_strict_bool(config["audit_input"], "config.audit_input")
    else:
        audit_input = False

    return FastPreviewJobSpec(
        workflow_key=WORKFLOW_KEY,
        reference_photo_url=photo_url,
        output_put_url=put_url,
        output_key=output_key,
        output_content_type=content_type,
        profile=profile,
        prompt=prompt,
        negative_prompt=neg_prompt,
        width=width,
        height=height,
        frames=frames,
        seed=seed,
        execution_mode=exec_mode,
        vae_precision=vae_precision,
        vae_tiling=vae_tiling,
        attention_backend=attn_backend,
        lora_strength=lora_strength,
        rife_batch_size=rife_batch_size,
        allow_experimental_conditioning=allow_exp_req,
        audit_input=audit_input,
        explicit_fields=explicit_fields,
    )


def validate_spec_against_engine_config(
    spec: FastPreviewJobSpec,
    engine_config: Any,
    *,
    active_residency_mode: ExecutionMode | None = None,
    lora_permanently_merged: bool | None = None,
    merged_lora_strength: float | None = None,
    vae_tiling_forced: bool = False,
) -> dict[str, Any]:
    """Enforce request-vs-engine compatibility BEFORE downloading inputs or running GPU work.

    Returns resolved effective settings to pass into `FastPreviewEngine.render(...)`.
    Raises `ContractValidationError` on any unsupported or conflicting override so no
    accepted parameter is ever silently ignored or mismatched against actual execution.
    """
    fp8_source = str(getattr(engine_config, "fp8_source"))
    cfg_exec_mode: ExecutionMode = getattr(engine_config, "execution_mode")
    cfg_vae_precision = str(getattr(engine_config, "vae_precision"))
    cfg_vae_tiling = str(getattr(engine_config, "vae_tiling"))
    cfg_rife_batch = int(getattr(engine_config, "rife_batch_size"))
    cfg_merged_strength = float(getattr(engine_config, "merged_lora_strength", DEFAULT_LORA_STRENGTH))

    # 1. Execution mode compatibility
    effective_exec = active_residency_mode or cfg_exec_mode
    if "execution_mode" in spec.explicit_fields and spec.execution_mode != ExecutionMode.AUTO:
        if fp8_source == "bf16_baseline" and spec.execution_mode != ExecutionMode.BF16_SEQUENTIAL:
            raise ContractValidationError(
                f"Requested execution_mode={spec.execution_mode.value!r} is incompatible with "
                f"worker fp8_source={fp8_source!r}"
            )
        if fp8_source != "bf16_baseline" and spec.execution_mode == ExecutionMode.BF16_SEQUENTIAL:
            raise ContractValidationError(
                f"Requested execution_mode='bf16_sequential' is incompatible with FP8 worker "
                f"fp8_source={fp8_source!r}"
            )
        if active_residency_mode is not None and spec.execution_mode != active_residency_mode:
            raise ContractValidationError(
                f"Requested execution_mode={spec.execution_mode.value!r} conflicts with active "
                f"worker residency mode {active_residency_mode.value!r}; omit execution_mode or pass 'auto'"
            )
        if active_residency_mode is None and cfg_exec_mode != ExecutionMode.AUTO and spec.execution_mode != cfg_exec_mode:
            raise ContractValidationError(
                f"Requested execution_mode={spec.execution_mode.value!r} conflicts with configured "
                f"worker execution_mode={cfg_exec_mode.value!r}"
            )

    # 2. VAE precision compatibility (shared VAE weights cannot safely switch precision mid-request)
    if "vae_precision" in spec.explicit_fields and spec.vae_precision != cfg_vae_precision:
        raise ContractValidationError(
            f"Requested vae_precision={spec.vae_precision!r} conflicts with active worker "
            f"vae_precision={cfg_vae_precision!r}"
        )
    effective_vae_precision = cfg_vae_precision

    # 3. VAE tiling compatibility (honored per render unless prior OOM permanently forced tiling)
    effective_vae_tiling = spec.vae_tiling if "vae_tiling" in spec.explicit_fields else cfg_vae_tiling
    if vae_tiling_forced and effective_vae_tiling == "off":
        raise ContractValidationError(
            "Requested vae_tiling='off' cannot be satisfied after worker OOM forced tiled VAE"
        )

    # 4. RIFE batch size (honored safely per render)
    effective_rife_batch = spec.rife_batch_size if "rife_batch_size" in spec.explicit_fields else cfg_rife_batch

    # 5. LoRA merge / strength fidelity (NEVER accept 0.65 and silently execute merged 1.0!)
    if lora_permanently_merged is None:
        lora_permanently_merged = (
            fp8_source in ("official_diffusers_quantize", "prequantized_safetensors")
            and bool(getattr(engine_config, "lora_merge_before_quant", True))
        )
    actual_merged_strength = (
        float(merged_lora_strength) if merged_lora_strength is not None else cfg_merged_strength
    )

    if not spec.profile.lightning:
        if lora_permanently_merged:
            raise ContractValidationError(
                f"Profile {spec.profile.name!r} has lightning=False, but this worker has LightX2V LoRA "
                f"permanently merged (strength={actual_merged_strength}); use an unmerged worker"
            )
        effective_lora_strength = 0.0
    else:
        if lora_permanently_merged:
            if abs(spec.lora_strength - actual_merged_strength) > 1e-6:
                raise ContractValidationError(
                    f"Requested lora_strength={spec.lora_strength} conflicts with permanently merged "
                    f"LightX2V expert strength={actual_merged_strength}; runtime strength overrides require "
                    "an unmerged worker (PP_LORA_MERGE_BEFORE_QUANT=0)"
                )
            effective_lora_strength = actual_merged_strength
        else:
            effective_lora_strength = spec.lora_strength

    return {
        "execution_mode_effective": effective_exec.value,
        "vae_precision_effective": effective_vae_precision,
        "vae_tiling_requested": effective_vae_tiling,
        "rife_batch_size_requested": effective_rife_batch,
        "lora_strength_requested": spec.lora_strength if spec.profile.lightning else 0.0,
        "lora_strength_effective": effective_lora_strength,
        "lora_permanently_merged": bool(lora_permanently_merged),
    }

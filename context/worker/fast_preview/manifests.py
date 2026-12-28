"""Immutable model manifest loader, external digest pins, official tree verification, and staging receipts.

Security & Provenance Invariants:
  - External normalized LF SHA-256 of `wan_fp8.lock.json` is pinned in code (`PINNED_FP8_LOCK_SHA256`).
  - Official Priority 2 `worker/identity/wan.lock.json` normalized LF SHA-256 is pinned in code
    (`PINNED_OFFICIAL_WAN_LOCK_SHA256`).
  - Every required official Wan 2.2 model file (model_index, scheduler, text_encoder, tokenizer,
    vae, transformer, transformer_2, LightX2V V1 adapters) can be verified against the trusted lock
    before loading or conversion.
  - Supports a one-time immutable staging receipt whose OWN SHA-256 must match an externally
    pinned operator digest (`expected_receipt_sha256` / `PP_TRUSTED_STAGING_RECEIPT_SHA256`),
    preventing 130 GB re-hashing on warm starts without ever trusting unpinned self-declared hashes.
  - Prequantized FP8 manifests require an independently trusted manifest SHA-256 by default
    (`require_trusted_digest=True`) and resolve relative checkpoint paths within the manifest's
    own directory so writable staging and read-only runtime mounts decouple cleanly.
  - Zero pickle code execution.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

LOCK_FILENAME = "wan_fp8.lock.json"

# External immutable normalized LF SHA-256 pins (verified outside the mutable lock JSON files).
PINNED_FP8_LOCK_SHA256 = "793403be7fdaf0c13b8f30ef97ad4f7ef19bf3689d79c355f68396d2f86a4de1"
PINNED_OFFICIAL_WAN_LOCK_SHA256 = "41aac53281ca6d42b02e7873c6178dcb40ceb0d20a622068618eb05ffb45e682"

OFFICIAL_WAN_REPO = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
OFFICIAL_WAN_REVISION = "596658fd9ca6b7b71d5057529bbf319ecbc61d74"
LIGHTX2V_REPO = "lightx2v/Wan2.2-Lightning"
LIGHTX2V_REVISION = "18bccf8884ec0a078eed79785eb4ef13ea16ce1e"
LIGHTX2V_HIGH_SHA256 = "d176c808d6fc461999b68e321efcb7501b20b8c3797523ed0df14f7d1deff11e"
LIGHTX2V_LOW_SHA256 = "024f21de095bc8fad9809ded3e9e49a2e170dcf27075da8145ba7d60d8aab7f9"

PREQUANT_SCHEMA_VERSION = 2
STAGING_RECEIPT_SCHEMA_VERSION = 1

FORBIDDEN_CHECKPOINT_EXTENSIONS = frozenset({".pt", ".pth", ".bin", ".ckpt", ".pickle", ".pkl"})

OFFICIAL_WAN_COMPONENT_PREFIXES: dict[str, tuple[str, ...]] = {
    "core_config": ("model_index.json", "scheduler/"),
    "transformer_configs": ("transformer/config.json", "transformer_2/config.json"),
    "text_encoder": ("text_encoder/",),
    "tokenizer": ("tokenizer/",),
    "vae": ("vae/",),
    "transformer": ("transformer/",),
    "transformer_2": ("transformer_2/",),
    "lightx2v_v1": ("Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/",),
}


class ManifestValidationError(ValueError):
    """Raised when an artifact violates hash, size, revision, provenance, or containment policy."""


def _normalized_sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def lock_digest(lock_path: Path | None = None) -> str:
    path = lock_path or Path(__file__).with_name(LOCK_FILENAME)
    return _normalized_sha256_bytes(path.read_bytes())


def load_fp8_lock(
    lock_path: Path | None = None,
    *,
    expected_sha256: str | None = PINNED_FP8_LOCK_SHA256,
) -> dict[str, Any]:
    """Load `wan_fp8.lock.json` after enforcing its externally pinned normalized SHA-256."""
    path = lock_path or Path(__file__).with_name(LOCK_FILENAME)
    if not path.is_file():
        raise ManifestValidationError(f"Missing FP8 lock file: {path}")
    raw = path.read_bytes()
    actual = _normalized_sha256_bytes(raw)
    if expected_sha256 is not None and actual.lower() != expected_sha256.lower():
        raise ManifestValidationError(
            f"FP8 lock SHA-256 mismatch for {path.name}: expected {expected_sha256}, got {actual}"
        )
    data = json.loads(raw.decode("utf-8"))
    if data.get("schema_version") != 1:
        raise ManifestValidationError(f"Unsupported FP8 lock schema_version: {data.get('schema_version')!r}")
    if data.get("official_diffusers_source", {}).get("lock_sha256") != PINNED_OFFICIAL_WAN_LOCK_SHA256:
        raise ManifestValidationError("FP8 lock official_diffusers_source.lock_sha256 does not match pinned P2 digest")
    return data


def official_wan_lock_path() -> Path:
    return Path(__file__).resolve().parent.parent / "identity" / "wan.lock.json"


def load_official_wan_lock(
    lock_path: Path | None = None,
    *,
    expected_sha256: str = PINNED_OFFICIAL_WAN_LOCK_SHA256,
) -> list[dict[str, Any]]:
    """Load Priority 2 `worker/identity/wan.lock.json` after verifying its pinned SHA-256."""
    path = lock_path or official_wan_lock_path()
    if not path.is_file():
        raise ManifestValidationError(f"Missing official Wan lock file: {path}")
    raw = path.read_bytes()
    actual = _normalized_sha256_bytes(raw)
    if actual.lower() != expected_sha256.lower():
        raise ManifestValidationError(
            f"Official Wan lock SHA-256 mismatch for {path.name}: expected {expected_sha256}, got {actual}"
        )
    records = json.loads(raw.decode("utf-8"))
    if not isinstance(records, list) or not records:
        raise ManifestValidationError("Official Wan lock must be a non-empty list")
    return records


def ensure_contained_path(base_dir: Path, relative_or_child: str | Path) -> Path:
    """Resolve child under base_dir and reject path traversal or external symlinks."""
    base_resolved = base_dir.resolve()
    candidate = Path(relative_or_child)
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        resolved = (base_resolved / candidate).resolve()
    if not resolved.is_relative_to(base_resolved):
        raise ManifestValidationError(f"Path escapes approved model root: {relative_or_child}")
    return resolved


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data, usedforsecurity=False).hexdigest()


def verify_pinned_file(path: Path, record: dict[str, Any], *, require_safetensors: bool = False) -> str:
    """Validate size and SHA-256 (or git blob ID for small JSON configs) of a staged file."""
    if not path.is_file():
        raise ManifestValidationError(f"Missing pinned file: {path}")
    if require_safetensors and path.suffix.lower() != ".safetensors":
        raise ManifestValidationError(f"Unsafe checkpoint format (expected .safetensors): {path.name}")
    if path.suffix.lower() in FORBIDDEN_CHECKPOINT_EXTENSIONS and record.get("role") != "rife_4_26":
        raise ManifestValidationError(f"Disallowed pickle-capable checkpoint extension: {path.name}")
    actual_size = path.stat().st_size
    expected_size = record.get("size")
    if expected_size is not None and actual_size != int(expected_size):
        raise ManifestValidationError(
            f"Size mismatch for {path.name}: expected {expected_size}, got {actual_size}"
        )
    expected_sha = record.get("sha256")
    if expected_sha:
        actual_sha = sha256_file(path)
        if actual_sha.lower() != str(expected_sha).lower():
            raise ManifestValidationError(
                f"SHA-256 mismatch for {path.name}: expected {expected_sha}, got {actual_sha}"
            )
        return actual_sha
    expected_git = record.get("git")
    if expected_git:
        actual_git = git_blob_sha1(path)
        if actual_git.lower() != str(expected_git).lower():
            raise ManifestValidationError(
                f"Git blob digest mismatch for {path.name}: expected {expected_git}, got {actual_git}"
            )
        return actual_git
    raise ManifestValidationError(f"Pinned record for {path.name} has neither sha256 nor git digest")


def _select_official_records(
    records: list[dict[str, Any]],
    components: tuple[str, ...] | list[str] | None,
) -> list[dict[str, Any]]:
    if components is None:
        return list(records)
    prefixes: list[str] = []
    for comp in components:
        if comp not in OFFICIAL_WAN_COMPONENT_PREFIXES:
            raise ManifestValidationError(
                f"Unknown Wan component {comp!r}; allowed: {sorted(OFFICIAL_WAN_COMPONENT_PREFIXES)}"
            )
        prefixes.extend(OFFICIAL_WAN_COMPONENT_PREFIXES[comp])
    selected = [
        r for r in records
        if any(r["name"] == p or r["name"].startswith(p) for p in prefixes)
    ]
    if not selected:
        raise ManifestValidationError(f"No official lock records matched components={components}")
    return selected


def write_staging_receipt(
    weights_dir: Path,
    receipt_path: Path,
    *,
    components: tuple[str, ...] | list[str] | None = None,
    include_comfy_fp8: bool = False,
    wan_lock_path: Path | None = None,
    fp8_lock_path: Path | None = None,
) -> tuple[Path, str, dict[str, Any]]:
    """Fully hash & verify staged weights once and emit an immutable staging receipt JSON.

    Operators pin the returned receipt SHA-256 into `PP_TRUSTED_STAGING_RECEIPT_SHA256`
    on read-only runtime mounts so warm cold-boots do not re-hash 130+ GB on every startup.
    """
    records = _select_official_records(load_official_wan_lock(wan_lock_path), components)
    fp8_lock = load_fp8_lock(fp8_lock_path)
    verified_entries: list[dict[str, Any]] = []

    for rec in records:
        target = ensure_contained_path(weights_dir, rec["name"])
        digest = verify_pinned_file(target, rec)
        verified_entries.append(
            {
                "name": rec["name"],
                "repo": rec["repo"],
                "revision": rec["revision"],
                "size": rec["size"],
                "digest_type": "sha256" if rec.get("sha256") else "git_sha1",
                "digest": digest,
            }
        )

    comfy_entries: list[dict[str, Any]] = []
    if include_comfy_fp8:
        for part in ("high", "low"):
            p, crec = verify_comfy_fp8_expert(weights_dir, part, lock=fp8_lock)
            comfy_entries.append(
                {
                    "role": crec["role"],
                    "name": str(p.resolve().relative_to(weights_dir.resolve())).replace("\\", "/"),
                    "size": crec["size"],
                    "sha256": crec["sha256"],
                }
            )

    payload = {
        "schema_version": STAGING_RECEIPT_SCHEMA_VERSION,
        "official_wan_lock_sha256": PINNED_OFFICIAL_WAN_LOCK_SHA256,
        "fp8_lock_sha256": lock_digest(fp8_lock_path),
        "components": sorted(components) if components is not None else sorted(OFFICIAL_WAN_COMPONENT_PREFIXES.keys()),
        "verified_official_files": verified_entries,
        "verified_comfy_fp8_files": comfy_entries,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    receipt_path.write_bytes(raw)
    receipt_sha = hashlib.sha256(raw).hexdigest()
    return receipt_path, receipt_sha, payload


def is_read_only_mount(path: Path) -> tuple[bool, str]:
    """Detect whether `path` resides on a kernel-enforced read-only filesystem mount.

    Trust boundary:
      - Fast staging-receipt validation skips full multi-GB SHA-256 re-hashing ONLY when
        `weights_dir` is provably mounted read-only (Linux `/proc/mounts` reports `ro`) or
        an operator has explicitly attested an externally enforced read-only volume via
        `PP_IMMUTABLE_WEIGHTS_VERIFIED=1`.
      - File-size checks alone NEVER prove unchanged model contents on mutable storage.
      - When immutability cannot be established, verification MUST fall back to full
        cryptographic digest verification of every required file.
    """
    resolved = path.resolve()
    proc_mounts = Path("/proc/mounts")
    if proc_mounts.is_file():
        try:
            best_mp: Path | None = None
            best_opts: list[str] = []
            for line in proc_mounts.read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.split()
                if len(parts) < 4:
                    continue
                mp = Path(parts[1].replace("\\040", " "))
                opts = parts[3].split(",")
                if resolved == mp or resolved.is_relative_to(mp):
                    if best_mp is None or len(str(mp)) > len(str(best_mp)):
                        best_mp = mp
                        best_opts = opts
            if best_mp is not None:
                if "ro" in best_opts:
                    return True, f"kernel_ro_mount:{best_mp}"
                return False, f"mutable_mount:{best_mp}"
        except OSError:
            pass
    if os.environ.get("PP_IMMUTABLE_WEIGHTS_VERIFIED") == "1":
        return True, "operator_attested_immutable_mount"
    return False, "immutability_unverified_host"


def verify_staging_receipt(
    weights_dir: Path,
    receipt_path: Path,
    *,
    expected_receipt_sha256: str,
    required_components: tuple[str, ...] | list[str] | None = None,
    wan_lock_path: Path | None = None,
    fp8_lock_path: Path | None = None,
    require_immutable_mount: bool = True,
) -> dict[str, Any]:
    """Validate an externally pinned staging receipt and enforce immutable-staging trust boundary.

    If `require_immutable_mount=True` and `weights_dir` cannot be established as an immutable
    read-only mount, automatically performs full cryptographic digest verification of every
    required file instead of trusting size-only presence checks on mutable storage.
    """
    if not expected_receipt_sha256 or len(expected_receipt_sha256.strip()) != 64:
        raise ManifestValidationError("Trusted staging receipt requires a 64-hex expected_receipt_sha256")
    if not receipt_path.is_file():
        raise ManifestValidationError(f"Trusted staging receipt not found: {receipt_path}")
    actual_sha = sha256_file(receipt_path)
    if actual_sha.lower() != expected_receipt_sha256.strip().lower():
        raise ManifestValidationError(
            f"Staging receipt SHA-256 mismatch: expected {expected_receipt_sha256}, got {actual_sha}"
        )
    payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != STAGING_RECEIPT_SCHEMA_VERSION:
        raise ManifestValidationError(f"Unsupported staging receipt schema_version: {payload.get('schema_version')!r}")
    if payload.get("official_wan_lock_sha256") != PINNED_OFFICIAL_WAN_LOCK_SHA256:
        raise ManifestValidationError("Staging receipt official_wan_lock_sha256 mismatch")
    if payload.get("fp8_lock_sha256") != lock_digest(fp8_lock_path):
        raise ManifestValidationError("Staging receipt fp8_lock_sha256 mismatch")

    immutable_ok, mount_reason = is_read_only_mount(weights_dir)
    need_full_rehash = bool(require_immutable_mount and not immutable_ok)

    expected_records = _select_official_records(load_official_wan_lock(wan_lock_path), required_components)
    receipt_by_name = {item["name"]: item for item in payload.get("verified_official_files", [])}
    for rec in expected_records:
        r_item = receipt_by_name.get(rec["name"])
        if r_item is None:
            raise ManifestValidationError(f"Staging receipt does not cover required file: {rec['name']}")
        expected_digest = rec["sha256"] if rec.get("sha256") else rec["git"]
        if r_item.get("digest") != expected_digest or int(r_item.get("size", -1)) != int(rec["size"]):
            raise ManifestValidationError(f"Staging receipt entry disagrees with pinned lock for {rec['name']}")
        target = ensure_contained_path(weights_dir, rec["name"])
        if not target.is_file() or target.stat().st_size != int(rec["size"]):
            raise ManifestValidationError(f"Staged file missing or wrong size under receipt check: {rec['name']}")
        # Always verify exact git blob hash for small config JSONs; and verify full SHA-256 when
        # mount immutability cannot be established (size checks alone NEVER prove unchanged contents).
        if need_full_rehash or not rec.get("sha256"):
            verify_pinned_file(target, rec)

    return {
        "mode": "full_digest_fallback_mutable_mount" if need_full_rehash else "trusted_immutable_staging_receipt",
        "immutable_mount_verified": immutable_ok,
        "mount_check": mount_reason,
        "receipt_sha256": actual_sha,
        "verified_count": len(expected_records),
    }


def verify_official_wan_tree(
    weights_dir: Path,
    *,
    components: tuple[str, ...] | list[str] | None = None,
    receipt_path: Path | None = None,
    expected_receipt_sha256: str | None = None,
    wan_lock_path: Path | None = None,
    fp8_lock_path: Path | None = None,
) -> dict[str, Any]:
    """Verify every required official Wan 2.2 file before loading or conversion.

    Uses fast pinned-receipt validation when BOTH `receipt_path` and `expected_receipt_sha256`
    are provided; otherwise computes full cryptographic digests for every selected file.
    """
    if receipt_path is not None or expected_receipt_sha256 is not None:
        if receipt_path is None or not expected_receipt_sha256:
            raise ManifestValidationError(
                "Trusted staging receipt requires BOTH receipt_path and expected_receipt_sha256"
            )
        return verify_staging_receipt(
            weights_dir,
            receipt_path,
            expected_receipt_sha256=expected_receipt_sha256,
            required_components=components,
            wan_lock_path=wan_lock_path,
            fp8_lock_path=fp8_lock_path,
        )

    records = _select_official_records(load_official_wan_lock(wan_lock_path), components)
    digests: dict[str, str] = {}
    for rec in records:
        target = ensure_contained_path(weights_dir, rec["name"])
        digests[rec["name"]] = verify_pinned_file(target, rec)
    return {
        "mode": "full_digest_verification",
        "verified_count": len(records),
        "digests": digests,
    }


def official_expert_shard_digests(part: str, *, wan_lock_path: Path | None = None) -> dict[str, str]:
    """Return pinned SHA-256 digests of the 12 official Diffusers safetensors shards for high/low."""
    if part not in ("high", "low"):
        raise ManifestValidationError(f"Unsupported expert part: {part!r}")
    prefix = "transformer/" if part == "high" else "transformer_2/"
    records = load_official_wan_lock(wan_lock_path)
    shards = {
        r["name"]: r["sha256"]
        for r in records
        if r["name"].startswith(prefix) and r["name"].endswith(".safetensors") and r.get("sha256")
    }
    if len(shards) != 12:
        raise ManifestValidationError(f"Expected 12 official shards for {part}, found {len(shards)}")
    return shards


def verify_comfy_fp8_expert(
    model_root: Path,
    part: str,
    *,
    lock: dict[str, Any] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Locate and cryptographically verify a pinned Comfy-Org Wan 2.2 scaled FP8 expert."""
    if part not in ("high", "low"):
        raise ManifestValidationError(f"Unsupported expert part: {part!r}")
    data = lock or load_fp8_lock()
    role = f"{part}_noise_fp8"
    files = data["comfy_fp8_experts"]["files"]
    record = next((item for item in files if item["role"] == role), None)
    if record is None:
        raise ManifestValidationError(f"No pinned Comfy FP8 entry for role {role}")
    candidates = [
        ensure_contained_path(model_root, record["name"]),
        ensure_contained_path(model_root, Path("diffusion_models") / Path(record["name"]).name),
        ensure_contained_path(model_root, Path(record["name"]).name),
    ]
    found = next((p for p in candidates if p.is_file()), None)
    if found is None:
        raise ManifestValidationError(
            f"Pinned FP8 expert {Path(record['name']).name} not found under {model_root}"
        )
    verify_pinned_file(found, record, require_safetensors=True)
    return found, record


def verify_lightx2v_v1_adapter(
    model_root: Path,
    part: str,
    *,
    lock: dict[str, Any] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Locate and verify a pinned LightX2V V1 I2V 4-step rank-64 LoRA safetensors file."""
    if part not in ("high", "low"):
        raise ManifestValidationError(f"Unsupported LoRA expert part: {part!r}")
    data = lock or load_fp8_lock()
    role = f"{part}_noise_lora"
    record = next((item for item in data["lightx2v_v1_adapters"]["files"] if item["role"] == role), None)
    if record is None:
        raise ManifestValidationError(f"No pinned LightX2V V1 entry for role {role}")
    candidates = [
        ensure_contained_path(model_root, record["name"]),
        ensure_contained_path(model_root, Path("loras") / Path(record["name"]).name),
    ]
    found = next((p for p in candidates if p.is_file()), None)
    if found is None:
        raise ManifestValidationError(f"Pinned LightX2V V1 adapter {record['name']} not found under {model_root}")
    verify_pinned_file(found, record, require_safetensors=True)
    return found, record


def verify_prequantized_manifest(
    manifest_path: Path,
    *,
    prequant_root: Path | None = None,
    expected_manifest_sha256: str | None = None,
    require_trusted_digest: bool = True,
    require_full_wan22_shards: bool = True,
    wan_lock_path: Path | None = None,
    fp8_lock_path: Path | None = None,
) -> dict[str, Any]:
    """Strictly verify a PlayPitch prequantized FP8 manifest and its referenced safetensors files.

    - Resolves checkpoint files relative to `manifest_path.parent` (contained under `prequant_root`),
      completely independent of read-only `/opt/wan-weights` so staging & read-only mounts work cleanly.
    - NEVER trusts an unpinned self-declared manifest unless `require_trusted_digest=False` is
      explicitly passed by an offline local conversion tool or unit test.
    """
    root = (prequant_root or manifest_path.parent).resolve()
    resolved_manifest = ensure_contained_path(root, manifest_path)
    if not resolved_manifest.is_file():
        raise ManifestValidationError(f"Pre-quantized manifest not found: {resolved_manifest}")

    actual_manifest_sha = sha256_file(resolved_manifest)
    pinned_sha = expected_manifest_sha256 or os.environ.get("PP_PREQUANTIZED_MANIFEST_SHA256")
    if require_trusted_digest:
        if not pinned_sha or len(pinned_sha.strip()) != 64:
            raise ManifestValidationError(
                "Refusing untrusted self-declared prequantized manifest: supply expected_manifest_sha256 "
                "or set PP_PREQUANTIZED_MANIFEST_SHA256 to an independently verified 64-hex SHA-256."
            )
    if pinned_sha:
        if actual_manifest_sha.lower() != pinned_sha.strip().lower():
            raise ManifestValidationError(
                f"Pre-quantized manifest SHA-256 mismatch: expected {pinned_sha.strip()}, got {actual_manifest_sha}"
            )

    try:
        payload = json.loads(resolved_manifest.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManifestValidationError(f"Corrupted prequantized manifest JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ManifestValidationError("Pre-quantized manifest must be a JSON object")

    required_top = {
        "schema_version",
        "source_repo",
        "source_revision",
        "source_lock_sha256",
        "fp8_lock_sha256",
        "quantization_format",
        "granularity",
        "lora_merged",
        "lora_strength",
        "lora_hashes",
        "experts",
    }
    missing = required_top - set(payload.keys())
    if missing:
        raise ManifestValidationError(f"Pre-quantized manifest missing required keys: {sorted(missing)}")

    if payload["schema_version"] != PREQUANT_SCHEMA_VERSION:
        raise ManifestValidationError(
            f"Unsupported pre-quantized schema_version: {payload['schema_version']!r} (expected {PREQUANT_SCHEMA_VERSION})"
        )
    if payload["source_repo"] != OFFICIAL_WAN_REPO:
        raise ManifestValidationError(f"Unapproved source_repo in manifest: {payload['source_repo']!r}")
    if payload["source_revision"] != OFFICIAL_WAN_REVISION:
        raise ManifestValidationError(
            f"Unapproved source_revision in manifest: {payload['source_revision']!r} (expected {OFFICIAL_WAN_REVISION})"
        )
    if payload["source_lock_sha256"] != PINNED_OFFICIAL_WAN_LOCK_SHA256:
        raise ManifestValidationError("Pre-quantized manifest source_lock_sha256 does not match pinned P2 Wan lock")
    expected_fp8_lock_sha = lock_digest(fp8_lock_path)
    if payload["fp8_lock_sha256"] != expected_fp8_lock_sha:
        raise ManifestValidationError("Pre-quantized manifest fp8_lock_sha256 does not match pinned P3A FP8 lock")
    if payload["quantization_format"] != "scaled_fp8_diffusers_v1":
        raise ManifestValidationError(f"Unsupported quantization_format: {payload['quantization_format']!r}")
    if payload["granularity"] not in ("per_row", "per_tensor"):
        raise ManifestValidationError(f"Unsupported granularity in manifest: {payload['granularity']!r}")

    lora_merged = payload["lora_merged"]
    if type(lora_merged) is not bool:
        raise ManifestValidationError("Pre-quantized manifest lora_merged must be a strict boolean")
    lora_strength = payload["lora_strength"]
    if isinstance(lora_strength, bool) or not isinstance(lora_strength, (int, float)) or not math.isfinite(float(lora_strength)):
        raise ManifestValidationError("Pre-quantized manifest lora_strength must be a finite number")
    lora_strength_f = float(lora_strength)
    if not (0.0 <= lora_strength_f <= 1.0):
        raise ManifestValidationError(f"Pre-quantized manifest lora_strength out of [0, 1]: {lora_strength_f}")

    lora_hashes = payload["lora_hashes"]
    if not isinstance(lora_hashes, dict):
        raise ManifestValidationError("Pre-quantized manifest lora_hashes must be an object")
    if lora_merged:
        if lora_strength_f <= 0.0:
            raise ManifestValidationError("lora_merged=true requires lora_strength > 0")
        if payload.get("lora_repo") != LIGHTX2V_REPO or payload.get("lora_revision") != LIGHTX2V_REVISION:
            raise ManifestValidationError("Pre-quantized merged LoRA repo/revision does not match pinned LightX2V V1")
        if require_full_wan22_shards:
            if lora_hashes.get("high") != LIGHTX2V_HIGH_SHA256 or lora_hashes.get("low") != LIGHTX2V_LOW_SHA256:
                raise ManifestValidationError("Pre-quantized manifest lora_hashes do not match pinned LightX2V V1 digests")
        else:
            if not lora_hashes.get("high") or not lora_hashes.get("low"):
                raise ManifestValidationError("Pre-quantized manifest missing high/low lora_hashes")
    else:
        if lora_strength_f != 0.0:
            raise ManifestValidationError("lora_merged=false requires lora_strength == 0.0")

    experts = payload["experts"]
    if not isinstance(experts, dict) or set(experts.keys()) != {"high", "low"}:
        raise ManifestValidationError("Pre-quantized manifest experts must contain exactly {'high', 'low'}")

    manifest_dir = resolved_manifest.parent
    resolved_files: dict[str, Path] = {}
    seen_shas: set[str] = set()
    for part in ("high", "low"):
        entry = experts.get(part)
        if not isinstance(entry, dict):
            raise ManifestValidationError(f"Pre-quantized manifest expert {part!r} must be an object")
        if entry.get("role") != part:
            raise ManifestValidationError(f"Conflicting expert role for {part!r}: got {entry.get('role')!r}")
        rel_file = entry.get("file")
        if not isinstance(rel_file, str) or not rel_file.strip() or Path(rel_file).is_absolute():
            raise ManifestValidationError(f"Expert {part!r} file must be a relative path within manifest directory")
        ckpt_path = ensure_contained_path(manifest_dir, rel_file)
        if not ckpt_path.resolve().is_relative_to(root):
            raise ManifestValidationError(f"Expert {part!r} checkpoint escapes prequant_root")
        actual_ckpt_sha = verify_pinned_file(ckpt_path, entry, require_safetensors=True)
        if actual_ckpt_sha in seen_shas:
            raise ManifestValidationError("Duplicate/swapped expert checkpoint SHA-256 across high and low experts")
        seen_shas.add(actual_ckpt_sha)

        q_count = entry.get("quantized_layer_count")
        q_names = entry.get("quantized_layer_names")
        if type(q_count) is not int or q_count <= 0:
            raise ManifestValidationError(f"Invalid quantized_layer_count for {part!r}: {q_count!r}")
        if not isinstance(q_names, list) or len(q_names) != q_count or len(set(q_names)) != q_count:
            raise ManifestValidationError(f"quantized_layer_names invalid or count mismatch for {part!r}")
        if require_full_wan22_shards:
            if q_count != 400:
                raise ManifestValidationError(f"Expected 400 quantized block linears for Wan 2.2 {part!r}, got {q_count}")
            expected_shards = official_expert_shard_digests(part, wan_lock_path=wan_lock_path)
            if entry.get("source_shards_sha256") != expected_shards:
                raise ManifestValidationError(f"source_shards_sha256 mismatch for official Wan 2.2 {part!r} expert")
        resolved_files[part] = ckpt_path

    enriched = dict(payload)
    enriched["_manifest_sha256"] = actual_manifest_sha
    enriched["_manifest_dir"] = str(manifest_dir)
    enriched["_resolved_expert_paths"] = {k: str(v) for k, v in resolved_files.items()}
    return enriched


def verify_reference_portrait(path: Path, *, lock: dict[str, Any] | None = None) -> str:
    """Verify the Priority 2 synthetic reference portrait matches its immutable SHA-256."""
    data = lock or load_fp8_lock()
    expected = data["reference_portrait"]["sha256"]
    actual = sha256_file(path)
    if actual.lower() != expected.lower():
        raise ManifestValidationError(
            f"Reference portrait SHA-256 mismatch: expected {expected}, got {actual}"
        )
    return actual

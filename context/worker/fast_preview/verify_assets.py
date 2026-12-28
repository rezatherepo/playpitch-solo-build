"""Dedicated offline asset verification & staging-receipt CLI for PlayPitch Priority 3A.1.

Verifies official Wan 2.2 weights (`worker/identity/wan.lock.json`), P3A FP8 lock
(`worker/fast_preview/wan_fp8.lock.json`), Priority 1 preview finishing assets
(`flownet.pkl`, YuNet, SFace), optional Comfy-Org FP8 experts, optional prequantized
manifests (requiring independent SHA-256 pin), and optional reference portrait.

Never downloads anything from the network.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from worker.preview.quality import verify as verify_preview_assets

from .fp8_checkpoint import inspect_comfy_fp8_header
from .manifests import (
    OFFICIAL_WAN_COMPONENT_PREFIXES,
    load_fp8_lock,
    verify_comfy_fp8_expert,
    verify_official_wan_tree,
    verify_prequantized_manifest,
    verify_reference_portrait,
    write_staging_receipt,
)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=Path("/opt/wan-weights"), help="Read-only official/comfy Wan weights root")
    p.add_argument("--assets", type=Path, default=Path("/opt/preview-models"), help="Read-only RIFE/YuNet/SFace assets root")
    p.add_argument(
        "--components",
        nargs="+",
        choices=sorted(OFFICIAL_WAN_COMPONENT_PREFIXES.keys()),
        default=None,
        help="Subset of official Wan lock components to verify (default: all)",
    )
    p.add_argument("--skip-official-wan", action="store_true", help="Skip verifying official Wan 2.2 lock files")
    p.add_argument("--skip-preview-assets", action="store_true", help="Skip verifying RIFE/YuNet/SFace assets")
    p.add_argument("--verify-comfy-fp8", action="store_true", help="Verify pinned Comfy-Org scaled FP8 experts and headers")
    p.add_argument("--prequantized-manifest", type=Path, default=None, help="Verify prequantized FP8 manifest & safetensors")
    p.add_argument("--prequantized-manifest-sha256", default=None, help="Independently trusted SHA-256 of prequantized manifest")
    p.add_argument("--reference", type=Path, default=None, help="Verify Priority 2 synthetic reference portrait SHA-256")
    p.add_argument("--receipt", type=Path, default=None, help="Validate using an existing pinned staging receipt")
    p.add_argument("--receipt-sha256", default=None, help="Externally pinned SHA-256 for --receipt")
    p.add_argument(
        "--write-receipt",
        type=Path,
        default=None,
        help="Write a verified immutable staging receipt JSON to a WRITABLE path and print its SHA-256",
    )
    return p


def run_verification(args: argparse.Namespace) -> dict[str, Any]:
    fp8_lock = load_fp8_lock()
    report: dict[str, Any] = {"ok": True, "checks": {}}

    if not args.skip_preview_assets:
        verify_preview_assets(args.assets)
        report["checks"]["preview_assets"] = {"status": "verified", "dir": str(args.assets)}

    if args.reference is not None:
        ref_sha = verify_reference_portrait(args.reference, lock=fp8_lock)
        report["checks"]["reference_portrait"] = {"status": "verified", "sha256": ref_sha}

    if not args.skip_official_wan:
        if args.write_receipt is not None:
            r_path, r_sha, _ = write_staging_receipt(
                args.weights,
                args.write_receipt,
                components=args.components,
                include_comfy_fp8=args.verify_comfy_fp8,
            )
            report["checks"]["official_wan"] = {
                "status": "verified_and_receipt_written",
                "receipt_path": str(r_path),
                "receipt_sha256": r_sha,
            }
        else:
            res = verify_official_wan_tree(
                args.weights,
                components=args.components,
                receipt_path=args.receipt,
                expected_receipt_sha256=args.receipt_sha256,
            )
            report["checks"]["official_wan"] = {"status": "verified", **res}

    if args.verify_comfy_fp8 and args.write_receipt is None:
        comfy_rep: dict[str, Any] = {}
        for part in ("high", "low"):
            ckpt_path, rec = verify_comfy_fp8_expert(args.weights, part, lock=fp8_lock)
            hdr = inspect_comfy_fp8_header(ckpt_path, num_blocks=40, require_full_wan22=True)
            comfy_rep[part] = {
                "file": str(ckpt_path),
                "sha256": rec["sha256"],
                "total_tensors": hdr.total_tensors,
                "fp8_weight_count": hdr.fp8_weight_count,
            }
        report["checks"]["comfy_fp8"] = comfy_rep

    if args.prequantized_manifest is not None:
        pq = verify_prequantized_manifest(
            args.prequantized_manifest,
            expected_manifest_sha256=args.prequantized_manifest_sha256,
            require_trusted_digest=True,
        )
        report["checks"]["prequantized_manifest"] = {
            "status": "verified",
            "manifest_sha256": pq["_manifest_sha256"],
            "granularity": pq["granularity"],
            "lora_merged": pq["lora_merged"],
            "lora_strength": pq["lora_strength"],
        }

    return report


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = run_verification(args)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

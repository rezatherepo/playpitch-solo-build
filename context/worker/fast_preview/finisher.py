"""Optimized Priority 1 finishing wrapper preserving every delivery and QA invariant.

Preserved Priority 1 invariants:
  - Direct RGB handoff (prefers on-device uint8 `[T, 3, H, W]` converted once to float32
    without duplicate float32 GPU clones; also supports uint8 CPU numpy and legacy float GPU input)
  - Exact 5.000 s (81 -> 120 frames) or 8.000 s (129 -> 192 frames) at 24 fps CFR, 720x1280
  - Exact Practical-RIFE 4.26 (`flownet.pkl` SHA-256 verified) with float32 reflect padding
  - Linear-light exposure correction (exact P1 patches, ±0.18 EV, 0.07 EV/frame, 0.70 knee)
  - Linear-light separable Lanczos4 upscaling (477 visible cols for 480x848)
  - Cisco OpenH264 H.264 High MP4 with BT.709 / sRGB metadata and zero workflow tags
  - Full re-decode verification + mandatory QA on EVERY delivered frame (never skipped!)

Priority 3A.1 improvements:
  - Direct `frames_gpu_uint8` handoff eliminates the extra GPU float32 clone and avoids
    unnecessary full-clip GPU->CPU copies when `audit_input=False`.
  - Per-request `rife_batch_size` override honored safely (and droppable to 1 on OOM retry).
  - Clean `shutdown()` releases both RIFE model and QA ThreadPoolExecutor references.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from worker.preview import mp4
from worker.preview.finish import (
    apply_gain,
    exposure,
    i420,
    lanczos_weights,
    linear,
    pixels,
    resize_axis,
    rgb_from_yuv,
    schedule,
    srgb,
)
from worker.preview.ifnet import IFNet
from worker.preview.quality import Reviewer, verify


class FastPreviewFinisher:
    """In-process optimized wrapper around Priority 1's verified finishing pipeline."""

    def __init__(
        self,
        assets_dir: Path | str,
        *,
        device: torch.device | str = "cuda",
        rife_batch_size: int = 8,
        qa_workers: int | None = None,
    ) -> None:
        self.assets_dir = Path(assets_dir)
        verify(self.assets_dir)
        self.device = torch.device(device)
        if rife_batch_size < 1:
            raise ValueError("rife_batch_size must be >= 1")
        self.rife_batch_size = int(rife_batch_size)

        t0 = time.perf_counter()
        self.qa: Reviewer | None = Reviewer(self.assets_dir)
        if qa_workers is not None and qa_workers > 0:
            self.qa.pool.shutdown(wait=False)
            self.qa.pool = ThreadPoolExecutor(max_workers=min(int(qa_workers), os.cpu_count() or 1))
        else:
            target_workers = min(12, os.cpu_count() or 1)
            if target_workers > 6:
                self.qa.pool.shutdown(wait=False)
                self.qa.pool = ThreadPoolExecutor(max_workers=target_workers)

        self.net: IFNet | None = IFNet()
        weights = torch.load(self.assets_dir / "flownet.pkl", map_location="cpu", weights_only=True)
        weights = {
            k.removeprefix("module."): v
            for k, v in weights.items()
            if not k.removeprefix("module.").startswith(("teacher.", "caltime."))
        }
        self.net.load_state_dict(weights, strict=True)
        self.net.to(self.device).eval().requires_grad_(False)
        self.sync()
        self.init_s = time.perf_counter() - t0

    def sync(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    def _run_rife_interpolations(
        self,
        source: torch.Tensor,
        schedule_out: list[tuple[int, int]],
        *,
        batch_size: int,
    ) -> torch.Tensor:
        """Interpolate all 80 (or 128) fractional samples while preserving exact P1 schedule."""
        assert self.net is not None
        _, _, h, w = source.shape
        pad = (0, -w % 64, 0, -h % 64)
        padded = F.pad(source, pad, mode="reflect")
        target = source.new_empty((len(schedule_out), 3, h, w))

        by_third: dict[int, list[tuple[int, int]]] = {1: [], 2: []}
        for out_idx, (src_idx, third) in enumerate(schedule_out):
            if third == 0:
                target[out_idx].copy_(source[src_idx])
            else:
                by_third[third].append((out_idx, src_idx))

        bs = max(1, int(batch_size))
        for third in (1, 2):
            items = by_third[third]
            timestep = third / 3.0
            for start in range(0, len(items), bs):
                chunk = items[start : start + bs]
                pairs = torch.stack(
                    [padded[src_idx : src_idx + 2].flatten(0, 1) for _, src_idx in chunk],
                    dim=0,
                )
                preds = self.net(pairs, timestep=timestep, scale_list=[16, 8, 4, 2, 1])[2][-1]
                for local_i, (out_idx, _) in enumerate(chunk):
                    target[out_idx].copy_(preds[local_i, :, :h, :w])

        del padded
        return target

    @torch.inference_mode()
    def finish_rgb(
        self,
        frames_uint8: np.ndarray | None,
        *,
        anchor_rgb: np.ndarray,
        frames_gpu_uint8: torch.Tensor | None = None,
        frames_gpu_float: torch.Tensor | None = None,
        rife_batch_size: int | None = None,
        audit_input: bool = False,
        return_decoded_rgb: bool = False,
    ) -> tuple[bytes, dict[str, Any], np.ndarray | None]:
        """Finish direct RGB sequence into a verified 720x1280 24 fps CFR H.264 MP4 + QA report.

        ALWAYS decodes the actual encoded MP4 and reviews EVERY delivered frame.
        """
        if self.qa is None or self.net is None:
            raise RuntimeError("FastPreviewFinisher has been shut down")
        if anchor_rgb is None or not isinstance(anchor_rgb, np.ndarray) or anchor_rgb.ndim != 3 or anchor_rgb.shape[-1] != 3:
            raise ValueError("Expected RGB numpy array for independent portrait anchor")

        effective_rife_batch = int(rife_batch_size) if rife_batch_size is not None else self.rife_batch_size
        if not (1 <= effective_rife_batch <= 16):
            raise ValueError(f"rife_batch_size must be in [1, 16], got {effective_rife_batch}")

        started = tick = time.perf_counter()
        times: dict[str, float] = {}

        def mark(key: str) -> None:
            nonlocal tick
            self.sync()
            now = time.perf_counter()
            times[key] = round((now - tick) * 1000.0, 3)
            tick = now

        if frames_gpu_uint8 is not None:
            if (
                frames_gpu_uint8.dtype != torch.uint8
                or frames_gpu_uint8.ndim != 4
                or frames_gpu_uint8.shape[1] != 3
                or frames_gpu_uint8.shape[0] not in (81, 129)
                or tuple(frames_gpu_uint8.shape[2:4]) not in ((848, 480), (1024, 576), (1280, 720))
            ):
                raise ValueError(f"Unsupported GPU uint8 RGB tensor shape/dtype: {tuple(frames_gpu_uint8.shape)} {frames_gpu_uint8.dtype}")
            # Single uint8 -> float32 [0,1] cast on target device (no duplicate float32 GPU clone)
            source = frames_gpu_uint8.to(device=self.device, dtype=torch.float32).div_(255.0)
            handoff_mode = "direct_gpu_uint8"
            mark("rgb_transfer")
        elif frames_gpu_float is not None:
            if (
                frames_gpu_float.ndim != 4
                or frames_gpu_float.shape[1] != 3
                or frames_gpu_float.shape[0] not in (81, 129)
                or tuple(frames_gpu_float.shape[2:4]) not in ((848, 480), (1024, 576), (1280, 720))
            ):
                raise ValueError(f"Unsupported GPU RGB tensor shape: {tuple(frames_gpu_float.shape)}")
            source = frames_gpu_float.to(device=self.device, dtype=torch.float32).clone()
            handoff_mode = "direct_gpu_float"
            mark("rgb_transfer")
        else:
            if (
                not isinstance(frames_uint8, np.ndarray)
                or frames_uint8.dtype != np.uint8
                or frames_uint8.ndim != 4
                or frames_uint8.shape[-1] != 3
                or frames_uint8.shape[0] not in (81, 129)
                or frames_uint8.shape[1:3] not in ((848, 480), (1024, 576), (1280, 720))
            ):
                raise ValueError("Expected supported uint8 RGB sequence (81 or 129 frames, supported vertical raster)")
            source = torch.from_numpy(frames_uint8).to(device=self.device).permute(0, 3, 1, 2).contiguous().float().div_(255.0)
            handoff_mode = "direct_cpu_numpy"
            mark("rgb_transfer")

        n, _, h, w = source.shape
        schedule_out = schedule(n)
        count, score, reference, _ = self.qa.face(anchor_rgb)
        if count != 1 or score is None or score < 0.85:
            raise ValueError("unusable single-person anchor")
        mark("reference")

        report: dict[str, Any] = {
            "reference": "supplied_anchor",
            "rife": "4.26 / flownet.pkl sha256:45c7f74156704769dc9f85cfcaf8552e1e926f9399dcfa3a553dee88fac6f53f",
            "rife_batch_size": effective_rife_batch,
            "handoff_mode": handoff_mode,
            "interpolated": n - 1,
            "width": 720,
            "height": 1280,
        }
        if audit_input:
            raw_for_qa = frames_uint8 if frames_uint8 is not None else pixels(source)
            report["before"], report["before_rows"] = self.qa.review(raw_for_qa, 16, reference)
            mark("input_qa")

        ev = exposure(source)
        for i in range(0, n, 8):
            source[i : i + 8] = apply_gain(source[i : i + 8], ev[i : i + 8])
        report["ev"] = ev.tolist()
        mark("exposure")

        target = self._run_rife_interpolations(source, schedule_out, batch_size=effective_rife_batch)
        del source
        mark("rife")
        if not torch.isfinite(target).all():
            raise ValueError("non-finite RIFE result")

        xweights = lanczos_weights(w, 720, 9 * h / 16, self.device)
        yweights = lanczos_weights(h, 1280, h, self.device)
        yuv = np.empty((len(target), 1920, 720), np.uint8)
        for i in range(0, len(target), 12):
            x = linear(target[i : i + 12].clamp(0, 1))
            out = resize_axis(resize_axis(x, xweights, 3), yweights, 2)
            yuv[i : i + 12] = i420(srgb(out.clamp_(0, 1))).cpu().numpy()
        del target
        mark("lanczos_and_i420")

        output = mp4.encode(yuv)
        del yuv
        mark("encode_mux")

        decoded = mp4.decode(output, 24)
        if len(decoded) != len(schedule_out):
            raise ValueError("failed export validation")
        rgb_delivered = np.empty((len(decoded), 1280, 720, 3), np.uint8)
        for i in range(0, len(decoded), 12):
            rgb_delivered[i : i + 12] = pixels(rgb_from_yuv(decoded[i : i + 12], self.device))
        mark("verify_decode")

        # Mandatory full-frame QA on EVERY decoded frame — never skip frames
        report["after"], report["after_rows"] = self.qa.review(rgb_delivered, 24, reference)
        mark("delivery_qa")

        report["timings_ms"] = times
        report["total_ms"] = round((tick - started) * 1000.0, 3)
        report["gpu"] = torch.cuda.get_device_name(self.device) if self.device.type == "cuda" and torch.cuda.is_available() else "CPU"
        if self.device.type == "cuda" and torch.cuda.is_available():
            report["max_allocated_bytes"] = torch.cuda.max_memory_allocated(self.device)
            report["max_reserved_bytes"] = torch.cuda.max_memory_reserved(self.device)
        return output, report, (rgb_delivered if return_decoded_rgb else None)

    def shutdown(self) -> None:
        if self.qa is not None:
            try:
                self.qa.pool.shutdown(wait=False)
            except Exception:
                pass
            self.qa = None
        if self.net is not None:
            try:
                self.net.to("cpu")
            except Exception:
                pass
            self.net = None

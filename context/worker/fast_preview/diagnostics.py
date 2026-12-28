"""Priority 3A Quality Gate wrapper and expanded motion/flicker/detail diagnostics.

HARD INVARIANT:
  All Priority 1 QA thresholds and hold logic are delegated verbatim to
  `worker.preview.quality.summarize(rows, fps)`. No threshold is weakened.
  SFace cosine is reported strictly as reference continuity similarity, never as a
  calibrated probability. Static/frozen videos are explicitly flagged so a frozen
  render cannot win solely on high identity similarity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from worker.preview.quality import summarize as p1_summarize


def _contiguous_intervals(flags: list[bool], min_length: int = 1) -> list[list[int]]:
    intervals: list[list[int]] = []
    start: int | None = None
    for idx, flag in enumerate(flags):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            if idx - start >= min_length:
                intervals.append([start, idx - 1])
            start = None
    if start is not None and (len(flags) - start) >= min_length:
        intervals.append([start, len(flags) - 1])
    return intervals


def _laplacian_detail_energy(gray_roi: np.ndarray) -> float:
    if gray_roi.size == 0:
        return 0.0
    lap = cv2.Laplacian(gray_roi, cv2.CV_64F)
    return float(lap.var())


def track_delivery_motion_and_detail(
    rgb_frames: np.ndarray,
    assets_dir: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Compute per-frame luma step, YuNet facial geometry (when assets available), and face detail variance."""
    detector = None
    if assets_dir is not None:
        yunet_path = Path(assets_dir) / "face_detection_yunet_2023mar.onnx"
        if yunet_path.is_file() and hasattr(cv2, "FaceDetectorYN"):
            detector = cv2.FaceDetectorYN.create(str(yunet_path), "", (480, 854), 0.70, 0.30, 5000)

    rows: list[dict[str, Any]] = []
    prev_y: np.ndarray | None = None
    for j, rgb in enumerate(rgb_frames):
        # Compute standard Rec.709 8-bit luma plane for frame-to-frame motion and detail checks
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        abs_luma_step = None if prev_y is None else float(cv2.absdiff(prev_y, gray).mean())
        prev_y = gray

        dx_eye = None
        dy_eye = None
        nose_offset = None
        face_roi = gray[gray.shape[0] // 5 : (gray.shape[0] * 3) // 5, gray.shape[1] // 4 : (gray.shape[1] * 3) // 4]

        if detector is not None:
            h, w = rgb.shape[:2]
            tw = 480
            th = round(h * tw / w)
            small_bgr = cv2.cvtColor(cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
            detector.setInputSize((tw, th))
            faces = detector.detect(small_bgr)[1]
            if faces is not None and len(faces) == 1:
                face = faces[0]
                a, b, nose = face[4:10].reshape(3, 2)
                centre = (a + b) / 2.0
                delta = b - a
                dist2 = float(delta @ delta)
                if dist2 > 100.0:
                    dx_eye = float(centre[0] / tw)
                    dy_eye = float(centre[1] / th)
                    nose_offset = float(((nose - centre) @ delta) / dist2)
                # Extract face ROI in native delivery coordinates for skin/edge detail energy
                sx = w / tw
                sy = h / th
                x0 = max(0, int(round(face[0] * sx)))
                y0 = max(0, int(round(face[1] * sy)))
                x1 = min(w, int(round((face[0] + face[2]) * sx)))
                y1 = min(h, int(round((face[1] + face[3]) * sy)))
                if x1 > x0 + 8 and y1 > y0 + 8:
                    face_roi = gray[y0:y1, x0:x1]

        rows.append(
            {
                "frame": j,
                "mean_abs_luma_step": abs_luma_step,
                "dx_eye": dx_eye,
                "dy_eye": dy_eye,
                "nose_offset": nose_offset,
                "face_laplacian_var": _laplacian_detail_energy(face_roi),
            }
        )
    return rows


def analyze_delivery_diagnostics(
    qa_rows: list[dict[str, Any]],
    fps: int,
    *,
    motion_rows: list[dict[str, Any]] | None = None,
    delivered_rgb: np.ndarray | None = None,
    assets_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Produce Stage 9 diagnostic analytics without altering Priority 1 gate decisions."""
    if not qa_rows:
        raise ValueError("qa_rows must be non-empty")

    if motion_rows is None and delivered_rgb is not None:
        motion_rows = track_delivery_motion_and_detail(delivered_rgb, assets_dir=assets_dir)

    # 1. Identity cosine distribution and sustained drift intervals (NOT a probability)
    raw_cos = [r.get("cosine") for r in qa_rows]
    valid_cos = [float(c) for c in raw_cos if c is not None and np.isfinite(c)]
    identity_diag: dict[str, Any] = {
        "interpretation": (
            "SFace cosine similarity vs supplied synthetic portrait; "
            "a screening continuity metric, NOT a probability or multi-view identity proof."
        ),
        "scored_frames": len(valid_cos),
        "total_frames": len(qa_rows),
    }
    if valid_cos:
        arr = np.array(valid_cos, dtype=np.float64)
        opening_vals = [float(c) for c in raw_cos[:5] if c is not None and np.isfinite(c)]
        opening_median = float(np.median(opening_vals)) if opening_vals else float(arr[0])
        drift_threshold = opening_median - 0.12
        low_flags = [(c is not None and float(c) < 0.75) for c in raw_cos]
        drift_flags = [(c is not None and float(c) < drift_threshold) for c in raw_cos]
        min_idx = int(
            min(
                (i for i, c in enumerate(raw_cos) if c is not None and np.isfinite(c)),
                key=lambda i: float(raw_cos[i]),
            )
        )
        tail_vals = [float(c) for c in raw_cos[-12:] if c is not None and np.isfinite(c)]
        identity_diag.update(
            {
                "mean": float(arr.mean()),
                "median": float(np.median(arr)),
                "minimum": float(arr.min()),
                "p05": float(np.percentile(arr, 5)),
                "min_frame_index": min_idx,
                "opening_median": opening_median,
                "tail12_mean": float(np.mean(tail_vals)) if tail_vals else None,
                "below_075_count": int(sum(low_flags)),
                "low_intervals_inclusive": _contiguous_intervals(low_flags, min_length=1),
                "sustained_low_intervals_ge3": _contiguous_intervals(low_flags, min_length=3),
                "drift_threshold": drift_threshold,
                "sustained_drift_intervals_ge5": _contiguous_intervals(drift_flags, min_length=5),
            }
        )

    # 2. Eye movement & blink candidates (heuristic correlation dips, not a clinical classifier)
    eye_vals = [(i, float(r["eye_match"])) for i, r in enumerate(qa_rows) if r.get("eye_match") is not None and np.isfinite(r["eye_match"])]
    blink_candidates: list[dict[str, Any]] = []
    lowest_eye_frame: int | None = None
    lowest_eye_corr: float | None = None
    if eye_vals:
        lowest_eye_frame, lowest_eye_corr = min(eye_vals, key=lambda pair: pair[1])
        dip_flags = [
            (r.get("eye_match") is not None and float(r["eye_match"]) < 0.68) for r in qa_rows
        ]
        for start, end in _contiguous_intervals(dip_flags, min_length=1):
            length = end - start + 1
            if length <= max(12, fps // 2):
                before_ok = start > 0 and qa_rows[start - 1].get("eye_match") is not None and float(qa_rows[start - 1]["eye_match"]) >= 0.72
                after_ok = (end + 1) < len(qa_rows) and qa_rows[end + 1].get("eye_match") is not None and float(qa_rows[end + 1]["eye_match"]) >= 0.72
                min_corr = min(float(qa_rows[k]["eye_match"]) for k in range(start, end + 1))
                blink_candidates.append(
                    {
                        "start_frame": start,
                        "end_frame": end,
                        "duration_frames": length,
                        "min_eye_correlation": min_corr,
                        "recovered": bool(before_ok and after_ok),
                    }
                )
    eye_diag = {
        "lowest_eye_correlation_frame": lowest_eye_frame,
        "lowest_eye_correlation": lowest_eye_corr,
        "blink_candidates": blink_candidates,
        "blink_candidate_count": len([b for b in blink_candidates if b["recovered"]]),
        "note": "Eye correlation dips are change heuristics (blinks, gaze shifts, or pose), not clinical blink ground truth.",
    }

    # 3. Temporal flicker (high-frequency second differences of global & patch L*)
    l_series = np.array([float(r["L"]) for r in qa_rows], dtype=np.float64)
    p_series = np.array([float(r["patch_L"]) for r in qa_rows], dtype=np.float64)
    h_series = np.array([float(r["holdout_L"]) for r in qa_rows], dtype=np.float64)
    if len(l_series) >= 3:
        d2_l = np.abs(np.diff(l_series, n=2))
        d2_p = np.abs(np.diff(p_series, n=2))
        d2_h = np.abs(np.diff(h_series, n=2))
        flicker_frames = [int(i + 1) for i, val in enumerate(d2_l) if val > 0.6]
        flicker_diag = {
            "mean_abs_second_diff_L": float(d2_l.mean()),
            "max_second_diff_L": float(d2_l.max()),
            "mean_abs_second_diff_patch_L": float(d2_p.mean()),
            "max_second_diff_patch_L": float(d2_p.max()),
            "mean_abs_second_diff_holdout_L": float(d2_h.mean()),
            "flicker_frame_indices": flicker_frames,
            "flicker_event_count": len(flicker_frames),
        }
    else:
        flicker_diag = {
            "mean_abs_second_diff_L": 0.0,
            "max_second_diff_L": 0.0,
            "mean_abs_second_diff_patch_L": 0.0,
            "max_second_diff_patch_L": 0.0,
            "mean_abs_second_diff_holdout_L": 0.0,
            "flicker_frame_indices": [],
            "flicker_event_count": 0,
        }

    # 4. Head-turn spread, motion amplitude, luma steps, frozen motion candidates, and skin/edge detail
    motion_diag: dict[str, Any] = {
        "valid_landmarks": 0,
        "nose_offset_p95_minus_p05": None,
        "dx_eye_p95_minus_p05": None,
        "dy_eye_p95_minus_p05": None,
        "mean_abs_luma_step": None,
        "p95_abs_luma_step": None,
        "max_abs_luma_step": None,
        "motion_amplitude_score": None,
        "frozen_motion_candidates": [],
        "frozen_frame_fraction": 0.0,
        "is_static_video_candidate": False,
    }
    detail_diag: dict[str, Any] = {
        "laplacian_var_start": None,
        "laplacian_var_mean": None,
        "laplacian_var_min": None,
        "laplacian_var_max": None,
        "laplacian_var_min_to_start_ratio": None,
        "edge_detail_drop_frames": [],
    }

    if motion_rows:
        luma_steps = [float(r["mean_abs_luma_step"]) for r in motion_rows if r.get("mean_abs_luma_step") is not None]
        if luma_steps:
            ls = np.array(luma_steps, dtype=np.float64)
            motion_diag["mean_abs_luma_step"] = float(ls.mean())
            motion_diag["p95_abs_luma_step"] = float(np.percentile(ls, 95))
            motion_diag["max_abs_luma_step"] = float(ls.max())

        good_lm = [r for r in motion_rows if r.get("nose_offset") is not None]
        motion_diag["valid_landmarks"] = len(good_lm)
        if len(good_lm) >= max(5, int(0.8 * len(motion_rows))):
            for key in ("nose_offset", "dx_eye", "dy_eye"):
                vals = [float(r[key]) for r in good_lm if r.get(key) is not None]
                lo, hi = np.percentile(vals, [5, 95])
                motion_diag[f"{key}_p95_minus_p05"] = float(hi - lo)

        # Detect frozen motion intervals (>= max(6, fps // 3) consecutive nearly-static frames)
        frozen_flags: list[bool] = [False]
        for idx in range(1, len(motion_rows)):
            step_val = motion_rows[idx].get("mean_abs_luma_step")
            low_luma = step_val is not None and float(step_val) < 0.35
            n_cur = motion_rows[idx].get("nose_offset")
            n_prev = motion_rows[idx - 1].get("nose_offset")
            low_pose = True if (n_cur is None or n_prev is None) else (abs(float(n_cur) - float(n_prev)) < 0.004)
            frozen_flags.append(bool(low_luma and low_pose))

        min_frozen_run = max(6, fps // 3)
        frozen_intervals = _contiguous_intervals(frozen_flags, min_length=min_frozen_run)
        frozen_frames = sum(end - start + 1 for start, end in frozen_intervals)
        motion_diag["frozen_motion_candidates"] = frozen_intervals
        motion_diag["frozen_frame_fraction"] = float(frozen_frames / max(1, len(motion_rows)))

        nose_spread = motion_diag["nose_offset_p95_minus_p05"]
        dx_spread = motion_diag["dx_eye_p95_minus_p05"] or 0.0
        dy_spread = motion_diag["dy_eye_p95_minus_p05"] or 0.0
        mean_luma = motion_diag["mean_abs_luma_step"] or 0.0
        if nose_spread is not None:
            # Composite relative amplitude indicator (higher = richer natural movement; 0 = static photo)
            motion_diag["motion_amplitude_score"] = float(
                0.5 * nose_spread + 0.3 * (dx_spread + dy_spread) + 0.2 * min(mean_luma / 2.5, 1.0)
            )
            motion_diag["is_static_video_candidate"] = bool(
                (nose_spread < 0.02 and mean_luma < 0.45) or motion_diag["frozen_frame_fraction"] >= 0.75
            )
        elif luma_steps:
            motion_diag["motion_amplitude_score"] = float(min(mean_luma / 2.5, 1.0))
            motion_diag["is_static_video_candidate"] = bool(
                mean_luma < 0.35 or motion_diag["frozen_frame_fraction"] >= 0.75
            )

        # Skin & edge detail tracking via face ROI Laplacian variance
        lap_vals = [float(r["face_laplacian_var"]) for r in motion_rows if r.get("face_laplacian_var") is not None]
        if lap_vals:
            lv = np.array(lap_vals, dtype=np.float64)
            start_v = float(lv[0])
            ratio = float(lv.min() / max(start_v, 1e-6)) if start_v > 0 else 1.0
            drop_frames = [
                int(motion_rows[i]["frame"])
                for i, v in enumerate(lap_vals)
                if start_v > 0 and (v / start_v) < 0.65
            ]
            detail_diag.update(
                {
                    "laplacian_var_start": start_v,
                    "laplacian_var_mean": float(lv.mean()),
                    "laplacian_var_min": float(lv.min()),
                    "laplacian_var_max": float(lv.max()),
                    "laplacian_var_min_to_start_ratio": ratio,
                    "edge_detail_drop_frames": drop_frames,
                }
            )

    return {
        "identity": identity_diag,
        "eye_motion": eye_diag,
        "motion": motion_diag,
        "flicker": flicker_diag,
        "detail": detail_diag,
    }


def evaluate_quality_gate(
    qa_rows: list[dict[str, Any]],
    fps: int,
    *,
    delivered_rgb: np.ndarray | None = None,
    motion_rows: list[dict[str, Any]] | None = None,
    assets_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run exact Priority 1 QA gates AND Stage 9 diagnostic analytics.

    Returns both `gate` (authoritative P1 decision/hold_reasons) and `diagnostics`.
    """
    gate = p1_summarize(qa_rows, fps)
    diagnostics = analyze_delivery_diagnostics(
        qa_rows,
        fps,
        motion_rows=motion_rows,
        delivered_rgb=delivered_rgb,
        assets_dir=assets_dir,
    )
    return {
        "gate": gate,
        "diagnostics": diagnostics,
    }

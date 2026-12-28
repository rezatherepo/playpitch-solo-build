"""One private Wan 2.2 Solo request over SSH stdio. No cloud storage SDK or fallback."""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import sys
import time
from uuid import UUID

MAX_INPUT = 16 * 1024 * 1024
MAX_VIDEO = 24 * 1024 * 1024
REPLAY = "0d2b325c6fe3de9576f0e4e3b5eaef853142ef509d748a33e69a764d56b4feba"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def parse_request(raw):
    if len(raw) > MAX_INPUT:
        raise ValueError("Oversize input")
    doc = json.loads(raw.decode("utf-8", errors="strict"))
    if not isinstance(doc, dict) or set(doc) != {"id", "prompt", "photo", "referenceSha256"}:
        raise ValueError("Unexpected fields")
    if str(UUID(doc["id"])) != doc["id"]:
        raise ValueError("Invalid job ID")
    text = doc["prompt"]
    if not isinstance(text, str) or not text.strip() or len(text) > 500 or text.strip() != text:
        raise ValueError("Invalid prompt")
    if any((ord(ch) < 32 and ch not in "\n\r\t") or ord(ch) == 127 for ch in text):
        raise ValueError("Invalid control character")
    text.encode("utf-8", errors="strict")
    photo = base64.b64decode(doc["photo"], validate=True)
    if not 0 < len(photo) <= 10 * 1024 * 1024 or digest(photo) != doc["referenceSha256"]:
        raise ValueError("Reference mismatch")
    return doc["id"], text, photo


def render_one(raw, engine, gpu):
    from .storage import decode_verified_rgb_image
    from worker.preview.mp4 import units
    job, prompt, photo = parse_request(raw)
    rgb = decode_verified_rgb_image(photo)
    started = time.monotonic()
    video, info, _ = engine.render(
        reference_rgb=rgb, reference_sha256=digest(photo), prompt=prompt,
        profile_name="p4", seed=424242, width=480, height=848, frames=81,
        negative_prompt=None, lora_strength=1.0, run_diagnostics=False, audit_input=False,
    )
    if (info.status != "ok" or info.input_image_sha256 != digest(photo) or info.prompt != prompt
            or info.profile != "p4" or info.seed != 424242 or info.step_count != 4
            or (info.native_width, info.native_height, info.native_frames) != (480, 848, 81)
            or info.negative_prompt is not None):
        raise ValueError("Engine input mismatch")
    qa = info.qa_summary
    response = dict(
        id=job, referenceSha256=info.input_image_sha256, promptSha256=digest(info.prompt.encode("utf-8")),
        profile=info.profile, runKind=info.run_kind, gpu=gpu, qa=qa,
        seconds=round(time.monotonic() - started, 3), renderS=info.total_render_s,
        finishS=info.total_finish_s, peakBytes=info.peak_allocated_gpu_bytes,
        oomCount=info.oom_count, loraHashes=info.lora_hashes,
    )
    if (info.qa_decision != "PASS" or info.qa_hold_reasons or qa.get("decision") != "PASS"
            or qa.get("hold_reasons") != [] or qa.get("single_face_frames") != 120
            or qa.get("adjacent_duplicates") != 0):
        return dict(response, ok=False, code="PREVIEW_QA_HOLD")
    if (not video or len(video) > MAX_VIDEO or digest(video) != info.output_sha256
            or digest(video) == REPLAY or qa.get("frames") != 120 or qa.get("fps") != 24
            or units(video, 24)[:3] != (720, 1280, 120)):
        raise ValueError("Invalid output")
    return dict(response, ok=True, outputSha256=digest(video),
                mp4=base64.b64encode(video).decode("ascii"))


def main():
    # Keep model progress and native library diagnostics out of the JSON channel.
    output = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    result = {"ok": False, "code": "SOLO_WORKER_FAILED"}
    stage = "input"
    try:
        if os.environ.get("PP_SOLO_OWNER_TRIAL") != "1":
            raise ValueError("Owner test mode required")
        raw = sys.stdin.buffer.read(MAX_INPUT + 1)
        parse_request(raw)
        stage = "hardware"
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required")
        gpu = torch.cuda.get_device_name(0)
        if torch.cuda.get_device_properties(0).total_memory < 42 * 1024**3:
            raise RuntimeError("Minimum memory not met")
        from .handler import get_engine
        stage = "engine"
        model = get_engine()
        try:
            with contextlib.redirect_stdout(sys.stderr):
                result = render_one(raw, model, gpu)
        finally:
            model.shutdown()
        payload = json.dumps(result, ensure_ascii=False, allow_nan=False, default=lambda x: x.item())
    except Exception as exc:
        # No raw reference, prompt, command line, or traceback in website responses.
        payload = json.dumps({"ok": False, "code": "SOLO_WORKER_FAILED", "stage": stage,
                              "type": type(exc).__name__})
    output.write(payload.encode("utf-8") + b"\n")
    output.close()


if __name__ == "__main__":
    main()

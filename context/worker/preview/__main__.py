"""Private replays only. Held artifacts stay local and must never be delivered."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import cv2
import numpy as np
import torch

from .finish import Preview


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("private_dir", type=Path)
    p.add_argument("--assets", type=Path, default=Path("models"))
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--runs", type=int, default=1, help="warm replays after initial audit")
    p.add_argument("--limit-seconds", type=float, default=720)
    args = p.parse_args()
    os.umask(0o077)
    dest = args.private_dir
    dest.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    worker = Preview(args.assets, args.device)
    setup = (time.perf_counter()-start)*1000
    data = args.source.read_bytes()
    finished, report = worker.convert(data, audit_input=True)
    report.update(model_init_ms=round(setup, 3), source_sha256=hashlib.sha256(data).hexdigest(),
                  output_sha256=hashlib.sha256(finished).hexdigest(), torch_version=torch.__version__,
                  cuda=torch.version.cuda, python=platform.python_version(), opencv=cv2.__version__)
    (dest/"preview.mp4").write_bytes(finished)
    (dest/"qa.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps({k: report[k] for k in ("gpu", "model_init_ms", "total_ms", "timings_ms", "after")}), flush=True)
    times = []
    with (dest/"bench.jsonl").open("w") as log:
        for i in range(args.runs):
            if time.perf_counter()-start > args.limit_seconds:
                break
            video, result = worker.convert(data)
            row = dict(run=i+1, total_ms=result["total_ms"], stages=result["timings_ms"],
                       decision=result["after"]["decision"], sha256=hashlib.sha256(video).hexdigest(),
                       peak_bytes=result.get("max_allocated_bytes"))
            times.append(row["total_ms"])
            print(json.dumps(row), file=log, flush=True)
            if i == 0 or (i+1)%10 == 0:
                print("Warm replays:", i+1, "p50, p95 ms:", np.percentile(times, [50, 95]), flush=True)


if __name__ == "__main__":
    main()

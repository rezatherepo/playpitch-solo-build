"""One-time offline staging from a locally held publisher archive and ONNX files."""
import argparse
import hashlib
from pathlib import Path
import zipfile

from .quality import HASHES, verify

RIFE_ARCHIVE = "c2452dd2b244947d4be580156bbead60d6b72af5736860f7d6b3f99648c9c4cc"


def stage(archive, onnx_dir, target):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != RIFE_ARCHIVE:
        raise ValueError("RIFE archive digest mismatch")
    with zipfile.ZipFile(archive) as z:
        payload = {"flownet.pkl": z.read("train_log/flownet.pkl")}
    for name in HASHES:
        if name.endswith(".onnx"):
            payload[name] = (onnx_dir/name).read_bytes()
    for name, data in payload.items():
        if hashlib.sha256(data).hexdigest() != HASHES[name]:
            raise ValueError("Bad digest: " + name)
    target.mkdir(parents=True, exist_ok=True)
    for name, data in payload.items():
        path = target/name
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[name]:
                raise ValueError("Refusing to replace a different file: " + name)
        else:
            with path.open("xb") as f:
                f.write(data)
    verify(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "onnx_dir", "target"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    stage(args.archive, args.onnx_dir, args.target)
    print("Verified RIFE, YuNet and SFace")

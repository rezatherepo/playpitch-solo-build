"""Per-frame diagnostics. Never serialize face embeddings or aligned crops."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
import threading
from pathlib import Path

import cv2
import numpy as np

HASHES = {
    "flownet.pkl": "45c7f74156704769dc9f85cfcaf8552e1e926f9399dcfa3a553dee88fac6f53f",
    "face_detection_yunet_2023mar.onnx": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    "face_recognition_sface_2021dec.onnx": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
}


def verify(directory):
    for name, expected in HASHES.items():
        if hashlib.sha256((Path(directory)/name).read_bytes()).hexdigest() != expected:
            raise ValueError("Incorrect asset hash: " + name)


def region(a, bounds):
    h, w = a.shape[:2]
    x, y, right, bottom = bounds
    return a[round(y*h/848):round(bottom*h/848), round(x*w/480):round(right*w/480)]


def streak(flags, length):
    count = 0
    for flag in flags:
        count = count+1 if flag else 0
        if count >= length:
            return True
    return False


class Reviewer:
    def __init__(self, directory):
        import os
        cv2.setNumThreads(1)
        self.directory = directory
        self.local = threading.local()
        self.pool = ThreadPoolExecutor(max_workers=min(6, os.cpu_count() or 1))

    def face(self, rgb):
        # OpenCV DNN instances have mutable state, so each thread has its own pair.
        if not hasattr(self.local, "rec"):
            self.local.det = cv2.FaceDetectorYN.create(
                str(self.directory/"face_detection_yunet_2023mar.onnx"), "", (480, 848), .70, .30, 5000)
            self.local.rec = cv2.FaceRecognizerSF.create(
                str(self.directory/"face_recognition_sface_2021dec.onnx"), "")
        # Match scales for both runs. Keep their actual aspect ratio.
        w = 480
        h = round(rgb.shape[0] * w / rgb.shape[1])
        small = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
        self.local.det.setInputSize((w, h))
        faces = self.local.det.detect(bgr)[1]
        if faces is None or len(faces) != 1:
            return (0 if faces is None else len(faces)), None, None, None
        aligned = self.local.rec.alignCrop(bgr, faces[0])
        emb = self.local.rec.feature(aligned).reshape(-1).copy()
        emb /= np.linalg.norm(emb) + 1e-12
        patches = aligned[45:59, :, 1]
        eyes = np.stack([patches[:, x-12:x+12].ravel() for x in (38, 74)]).astype(np.float32)
        eyes -= eyes.mean(1, keepdims=True)
        eyes /= np.linalg.norm(eyes, axis=1, keepdims=True) + 1e-6
        return 1, float(faces[0, -1]), emb, eyes

    def review(self, rgb, fps, reference):
        # All frames, including RIFE estimates, are decoded from the actual container.
        rows, eye_history = [], []
        previous = None
        def analyze(im):
            lab = cv2.cvtColor(im, cv2.COLOR_RGB2Lab)[:, :, 0]
            return (self.face(im), float(lab.mean()*100/255),
                    float(region(lab, (10, 8, 290, 64)).mean()*100/255),
                    float(region(lab, (397, 8, 465, 58)).mean()*100/255))

        for j, (face, mean_l, bg_l, check_l) in enumerate(self.pool.map(analyze, rgb)):
            im = rgb[j]
            count, score, feature, eyes = face
            earlier = eye_history[-(fps//2)] if j >= fps//2 else None
            eye_history.append(eyes)
            rows.append(dict(frame=j, pts=j/fps, L=mean_l, patch_L=bg_l, holdout_L=check_l,
                             faces=count, detection=score,
                             cosine=None if feature is None else float(feature @ reference),
                             eye_match=None if earlier is None or eyes is None else
                             float((earlier * eyes).sum(1).min()),
                             duplicate=previous is not None and np.array_equal(im, previous)))
            previous = im
        return summarize(rows, fps), rows


def summarize(rows, fps):
    summary = {"frames": len(rows), "fps": fps, "duration_s": len(rows)/fps,
               "single_face_frames": sum(r["faces"] == 1 for r in rows),
               "adjacent_duplicates": sum(r["duplicate"] for r in rows)}
    flags = []
    for name in ("L", "patch_L", "holdout_L"):
        v = np.array([r[name] for r in rows])
        span, jump = float(np.ptp(v)), float(abs(np.diff(v)).max())
        summary[name] = dict(start=v[0], end=v[-1], span=span, max_step=jump)
        if name != "L" and (span > 2 or jump > 1):
            flags.append("EXPOSURE_"+name.upper())
    if summary["adjacent_duplicates"]:
        flags.append("DUPLICATE")
    if any(r["faces"] != 1 or (r["detection"] or 0) < .85 for r in rows):
        flags.append("FACE_TRACK")
    scores = np.array([r["cosine"] if r["cosine"] is not None else np.nan for r in rows])
    if np.isfinite(scores).all():
        opening = float(np.median(scores[:5]))
        summary["cosine"] = dict(mean=float(scores.mean()), minimum=float(scores.min()),
                                 opening_median=opening, end=float(scores[-1]),
                                 below_075=int((scores < .75).sum()))
        if streak(scores < .75, 3):
            flags.append("LOW_LIKENESS")
        if streak(scores < opening-.12, 5):
            flags.append("IDENTITY_DRIFT")
    else:
        flags.append("IDENTITY_UNSCORABLE")
    # A change detector, not a claim that a blink, gaze shift or bad crop is the cause.
    tail = [r["eye_match"] for r in rows[-3:]]
    ending = None if None in tail else float(np.median(tail))
    summary["end_eye_correlation"] = ending
    if ending is None or not np.isfinite(ending) or ending < .73:
        flags.append("UNSETTLED_END")
    summary.update(hold_reasons=flags, decision="HOLD" if flags else "PASS")
    return summary

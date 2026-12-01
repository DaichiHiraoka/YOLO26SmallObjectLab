"""Checks behind "local super-resolution, only when unstable, keeps detections cheaply".

Exploratory: run on the development recordings (11/10, 11/17), never on the
held-out evaluation recordings of the main shoot. Each pass replays one
recording, shares the full-frame detection among its variants, and scores
them against the reviewed annotations. Three questions:

1. Is it the super-resolution? Same crop (padding 20% per side), same trigger,
   same scale x4; only the image processing differs: ESPCN, bicubic, Lanczos,
   bicubic after CLAHE (local contrast), bicubic after gamma brightening,
   bicubic then unsharp masking, and the crop alone (YOLO's letterbox enlarges it).
2. Is "only when unstable" needed? ESPCN x4 with the default trigger, on every
   frame with a target, on low/dropping confidence only, only while the target
   is lost, and at random with the same rate as the confidence-only trigger.
3. Would the same time spent elsewhere do as well? Full-frame detection only,
   with a larger input size, a larger detector or a lower threshold
   (separate passes, since the full-frame detection itself changes).

The default-trigger ESPCN and bicubic variants are the runner's "fixed" and
"bicubic"; they must reproduce its numbers (checked in the summary).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from small_object_lab.metrics import Detection  # noqa: E402
from small_object_lab.research.evaluation import evaluate_predictions  # noqa: E402
from small_object_lab.research.runner import (  # noqa: E402
    PREDICTION_FIELDS, Action, ExperimentConfig, InferenceBackend, detection_dict, execute_action,
    within_budget)
from small_object_lab.research.sources import FrameSource  # noqa: E402
from small_object_lab.research.tracking import TargetTracker, needs_enhancement  # noqa: E402

PADDING, SCALE = 0.2, 4
# name: (image processing, trigger)
ENHANCE_VARIANTS = {
    "espcn": ("sr", "default"), "bicubic": ("bicubic", "default"), "lanczos": ("lanczos", "default"),
    "clahe_bicubic": ("clahe", "default"), "gamma_bicubic": ("gamma", "default"),
    "bicubic_sharpen": ("sharpen", "default"), "crop_only": ("crop", "default"),
}
TRIGGER_VARIANTS = {
    "espcn_always": ("sr", "always"), "espcn_confidence": ("sr", "confidence"), "espcn_missing": ("sr", "missing"),
}
RANDOM_SEEDS = (0, 1, 2)
# (name, model, imgsz, confidence) for question 3
DETECTOR_PASSES = [("n960_c020", "yolo26n.pt", 960, 0.20), ("n1280", "yolo26n.pt", 1280, 0.20),
                   ("n1920", "yolo26n.pt", 1920, 0.20), ("s960", "yolo26s.pt", 960, 0.20),
                   ("s1280", "yolo26s.pt", 1280, 0.20), ("n960_c010", "yolo26n.pt", 960, 0.10),
                   ("n960_c005", "yolo26n.pt", 960, 0.05)]


class AblationBackend(InferenceBackend):
    def enhance(self, crop: np.ndarray, action: Action) -> np.ndarray:
        bicubic = lambda image: cv2.resize(image, None, fx=action.scale, fy=action.scale,  # noqa: E731
                                           interpolation=cv2.INTER_CUBIC)
        if action.kind == "lanczos":
            return cv2.resize(crop, None, fx=action.scale, fy=action.scale, interpolation=cv2.INTER_LANCZOS4)
        if action.kind == "clahe":
            lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
            lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(lab[..., 0])
            return bicubic(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR))
        if action.kind == "gamma":
            # brighten so the crop's mean luminance becomes mid-grey (never darken)
            mean = float(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).mean()) / 255
            gamma = min(1.0, math.log(0.5) / math.log(min(max(mean, 1e-3), 0.999)))
            table = np.clip(((np.arange(256) / 255) ** gamma) * 255 + 0.5, 0, 255).astype(np.uint8)
            return bicubic(cv2.LUT(crop, table))
        if action.kind == "sharpen":
            up = bicubic(crop)
            return cv2.addWeighted(up, 2.0, cv2.GaussianBlur(up, (0, 0), 2.0), -1.0, 0)
        return super().enhance(crop, action)


class Variant:
    """The runner's fixed method with a chosen image processing and trigger."""

    def __init__(self, name: str, kind: str, trigger: str, config: ExperimentConfig,
                 rate: float = 0.0, seed: int = 0) -> None:
        self.name, self.kind, self.trigger, self.config = name, kind, trigger, config
        self.tracker = TargetTracker(config.retention_s)
        self.rate, self.rng = rate, np.random.default_rng(seed)
        self.action = Action(kind, PADDING, 1 if kind == "crop" else SCALE)
        self.attempts = self.eligible = 0

    def fires(self, features: dict, missing: bool) -> bool:
        if self.trigger == "default":
            return needs_enhancement(features, missing=missing, trigger_confidence=self.config.trigger_confidence,
                                     trigger_area_pct=self.config.trigger_area_pct)
        if self.trigger == "always":
            return True
        if self.trigger == "confidence":
            return bool(missing or features["confidence"] <= self.config.trigger_confidence
                        or features["confidence_change"] <= -0.15)
        if self.trigger == "missing":
            return missing
        if self.trigger == "random":
            return bool(self.rng.random() < self.rate)
        raise ValueError(self.trigger)

    def process(self, backend, frame, base, timestamp_s):
        started = time.perf_counter()
        current = self.tracker.match(base, timestamp_s)
        target = current or self.tracker.predict(timestamp_s)
        final, action_id = current, "none"
        h, w = frame.shape[:2]
        # Every variant attempts exactly where ESPCN x4 at this padding would fit.
        eligible = target is not None and within_budget(target, w, h, Action("sr", PADDING, SCALE), self.config)
        self.eligible += eligible
        if eligible and self.fires(self.tracker.features(target, timestamp_s, w, h, current is not None),
                                   current is None):
            attempt = execute_action(backend, frame, target, current, self.action, self.config)
            self.attempts += 1
            action_id = attempt["action_id"]
            if attempt["adopted"]:
                final = Detection(**attempt["detection"])
        self.tracker.update(final, timestamp_s)
        backend.synchronize()
        return final, action_id, (time.perf_counter() - started) * 1000


def replay(recording: Path, out: Path, *, model: str, imgsz: int, confidence: float,
           variants: dict[str, tuple[str, str, float, int]]) -> dict:
    """One pass; returns per-variant timing and attempt counts. variants: name -> (kind, trigger, rate, seed)."""
    config = ExperimentConfig(label="cup", confidence=confidence, imgsz=imgsz, sr_model="espcn")
    backend = AblationBackend(ROOT / model, sr_model="espcn")
    source = FrameSource(recording)
    engines = [Variant(name, kind, trigger, config, rate, seed) for name, (kind, trigger, rate, seed) in variants.items()]
    out.mkdir(parents=True, exist_ok=False)
    times = {"baseline": []} | {e.name: [] for e in engines}
    with (out / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        tracker = TargetTracker(config.retention_s)  # baseline: tracking only
        for i, item in enumerate(source):
            frame, ts = item.image, item.timestamp_s
            if i == 0:
                backend.warmup(frame, config, local=bool(engines))
            backend.synchronize()
            started = time.perf_counter()
            base = backend.detect(frame, config)
            backend.synchronize()
            base_ms = (time.perf_counter() - started) * 1000
            current = tracker.match(base, ts)
            tracker.update(current, ts)
            rows = [("baseline", current, "none", base_ms)]
            for engine in engines:
                final, action_id, overhead = engine.process(backend, frame, base, ts)
                rows.append((engine.name, final, action_id, base_ms + overhead))
            for name, final, action_id, ms in rows:
                row = {"session_id": source.session_id, "method": name, "frame_id": item.frame_id,
                       "timestamp_s": ts, "track_id": "1" if final else "", "observed": int(final is not None),
                       "inference_ms": ms, "action_id": action_id}
                row.update(detection_dict(final) or {})
                writer.writerow(row)
                times[name].append(ms)
    summary = {name: {"mean_ms": float(np.mean(v)), "frames": len(v)} for name, v in times.items()}
    for engine in engines:
        summary[engine.name].update(attempts=engine.attempts, eligible=engine.eligible)
    meta = {"recording": str(recording), "session_id": source.session_id, "model": model, "config": asdict(config),
            "variants": {k: list(v) for k, v in variants.items()}, "summary": summary,
            "padding": PADDING, "scale": SCALE, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def score(out: Path, annotations: Path) -> dict:
    result = evaluate_predictions(out / "predictions.csv", annotations, iou_threshold=0.5)
    (out / "evaluation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return {g["method"]: g["detection"] for g in result["groups"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=Path)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New directory for this recording")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    spec = {name: (kind, trigger, 0.0, 0) for name, (kind, trigger) in (ENHANCE_VARIANTS | TRIGGER_VARIANTS).items()}
    first = replay(args.recording, out / "enhance_trigger", model="yolo26n.pt", imgsz=960, confidence=0.20,
                   variants=spec)
    score(out / "enhance_trigger", args.annotations)
    # random trigger: same share of attemptable frames as the confidence-only trigger
    rate = first["summary"]["espcn_confidence"]["attempts"] / first["summary"]["espcn_confidence"]["eligible"]
    replay(args.recording, out / "random", model="yolo26n.pt", imgsz=960, confidence=0.20,
           variants={f"espcn_random_s{seed}": ("sr", "random", rate, seed) for seed in RANDOM_SEEDS})
    score(out / "random", args.annotations)
    for name, model, imgsz, confidence in DETECTOR_PASSES:
        replay(args.recording, out / f"detector_{name}", model=model, imgsz=imgsz, confidence=confidence, variants={})
        score(out / f"detector_{name}", args.annotations)
    print(f"done {out}", flush=True)


if __name__ == "__main__":
    main()

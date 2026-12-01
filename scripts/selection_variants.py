"""Closed-loop check of two changes to the learned selector, on the development recordings.

Exploratory (11/10, 11/17), never on the held-out recordings of the main shoot.
Every variant runs in the same pass on the same full-frame detections with its own
tracker, so a failed re-detection ends its own track exactly as at run time.

1. Online update ("online"): while the target is lost, choose the crop padding
   (ESPCN x4 with 10/20/50% per side) by how often each one has re-detected the
   target so far in this recording. Success is "the local detection was adopted";
   no ground truth is used at run time. "learned_online" starts each padding at the
   selector's predicted utility for the frame (weight PRIOR_WEIGHT attempts) and
   only acts when the selector chooses to enlarge at all.
2. Fallback ("+fb"): when the chosen enlargement does not re-detect, try one more
   (fixed ESPCN x4 at 20%, or for the online variants the next-ranked padding).

References: the runner's fixed and learned (default trigger; must reproduce the
11/22 results), fixed and two fixed tries only while lost.

--model/--imgsz/--device/--threads/--variants rerun a subset with another detector,
input size or on the CPU only (threads are set after the model is loaded, since
Ultralytics resets them on import). Learned variants need --selector.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from small_object_lab.metrics import Detection  # noqa: E402
from small_object_lab.research.evaluation import evaluate_predictions  # noqa: E402
from small_object_lab.research.runner import (  # noqa: E402
    PREDICTION_FIELDS, Action, ExperimentConfig, InferenceBackend, available_actions, detection_dict,
    execute_action)
from small_object_lab.research.selector import FEATURE_CLIP, LearnedSelector, _feature_vector  # noqa: E402
from small_object_lab.research.sources import FrameSource  # noqa: E402
from small_object_lab.research.tracking import TargetTracker, needs_enhancement  # noqa: E402

P20, P50, P10 = (Action("sr", p, 4) for p in (0.2, 0.5, 0.1))
ARMS = (P20, P50, P10)  # ties go to the runner's fixed action first
PRIOR_WEIGHT = 3.0
# name: (trigger, policy, fallback)
VARIANTS = {
    "fixed": ("default", "fixed", False),
    "learned": ("default", "learned", False),
    "learned+fb": ("default", "learned", True),
    "learned_online": ("default", "learned_online", False),
    "learned_online+fb": ("default", "learned_online", True),
    "fixed_missing": ("missing", "fixed", False),
    "two_fixed_missing": ("missing", "two", False),
    "online_missing": ("missing", "online", False),
    "online_missing+fb": ("missing", "online", True),
}


class Engine:
    def __init__(self, name: str, trigger: str, policy: str, fallback: bool, config: ExperimentConfig,
                 selector: LearnedSelector | None) -> None:
        self.name, self.trigger, self.policy, self.fallback = name, trigger, policy, fallback
        self.config, self.selector = config, selector
        self.tracker = TargetTracker(config.retention_s)
        self.tried = {a.action_id: 0 for a in ARMS}
        self.adopted = {a.action_id: 0 for a in ARMS}
        self.attempts = 0

    def _utility(self, features: dict, action_id: str) -> float:
        s = self.selector
        vector = np.clip((_feature_vector(features) - s.mean) / s.scale, -FEATURE_CLIP, FEATURE_CLIP)
        return s._utility(action_id, np.concatenate(([1.0], vector)), features)

    def _ranked_arms(self, features: dict, feasible: set[str], prior: bool) -> list[Action]:
        def score(action: Action) -> float:
            n, k = self.tried[action.action_id], self.adopted[action.action_id]
            if prior:
                p = float(np.clip(self._utility(features, action.action_id), 0.02, 0.98))
                return (k + PRIOR_WEIGHT * p) / (n + PRIOR_WEIGHT)
            return (k + 1) / (n + 2)
        arms = [a for a in ARMS if a.action_id in feasible]
        return sorted(arms, key=lambda a: -score(a))  # stable: ties keep ARMS order

    def plan(self, features: dict, feasible: list[Action]) -> list[Action]:
        ids = {a.action_id for a in feasible}
        if self.policy == "fixed":
            plan = [P20]
        elif self.policy == "two":
            plan = [P20, P50]
        elif self.policy == "learned":
            choice = self.selector.choose(features, [a.action_id for a in feasible])
            plan = [] if choice == "none" else [next(a for a in feasible if a.action_id == choice)]
            if self.fallback and plan:
                plan.append(P20)
        elif self.policy == "online":
            plan = self._ranked_arms(features, ids, prior=False)[:2 if self.fallback else 1]
        elif self.policy == "learned_online":
            choice = self.selector.choose(features, [a.action_id for a in feasible])
            plan = [] if choice == "none" else self._ranked_arms(features, ids, prior=True)[:2 if self.fallback else 1]
        else:
            raise ValueError(self.policy)
        unique = []
        for action in plan:
            if action.action_id in ids and action not in unique:
                unique.append(action)
        return unique

    def process(self, backend, frame, base, timestamp_s):
        started = time.perf_counter()
        current = self.tracker.match(base, timestamp_s)
        target = current or self.tracker.predict(timestamp_s)
        final, action_ids = current, []
        if target is not None:
            h, w = frame.shape[:2]
            features = self.tracker.features(target, timestamp_s, w, h, current is not None)
            fire = (current is None if self.trigger == "missing" else
                    needs_enhancement(features, missing=current is None,
                                      trigger_confidence=self.config.trigger_confidence,
                                      trigger_area_pct=self.config.trigger_area_pct))
            if fire:
                for action in self.plan(features, available_actions(target, frame.shape, self.config)):
                    attempt = execute_action(backend, frame, target, current, action, self.config)
                    self.attempts += 1
                    action_ids.append(action.action_id)
                    if action.action_id in self.tried:
                        self.tried[action.action_id] += 1
                        self.adopted[action.action_id] += attempt["adopted"]
                    if attempt["adopted"]:
                        final = Detection(**attempt["detection"])
                        break
        self.tracker.update(final, timestamp_s)
        backend.synchronize()
        return final, "|".join(action_ids) or "none", (time.perf_counter() - started) * 1000


def replay(recording: Path, annotations: Path, selector_path: Path | None, out: Path, *, model: str = "yolo26n.pt",
           imgsz: int = 960, device: str = "auto", threads: int | None = None,
           variants: list[str] | None = None) -> dict:
    config = ExperimentConfig(label="cup", confidence=0.20, imgsz=imgsz, sr_model="espcn")
    variants = variants or list(VARIANTS)
    unknown = set(variants) - set(VARIANTS)
    if unknown:
        raise ValueError(f"Unknown variants: {sorted(unknown)}")
    source = FrameSource(recording)
    selector = None
    if any(VARIANTS[name][1].startswith("learned") for name in variants):
        if selector_path is None:
            raise ValueError("Learned variants need --selector")
        selector = LearnedSelector.load(selector_path)
        if source.session_id in selector.training_session_ids:
            raise ValueError("The selector was trained on this recording")
    backend = InferenceBackend(ROOT / model, sr_model="espcn", device=device)
    if threads:
        backend.torch.set_num_threads(threads)
    engines = [Engine(name, *VARIANTS[name], config, selector) for name in variants]
    out.mkdir(parents=True, exist_ok=False)
    times = {"baseline": []} | {e.name: [] for e in engines}
    with (out / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        tracker = TargetTracker(config.retention_s)
        for i, item in enumerate(source):
            frame, ts = item.image, item.timestamp_s
            if i == 0:
                backend.warmup(frame, config, local=True)
                if threads:  # Ultralytics resets the thread count on its first prediction
                    backend.torch.set_num_threads(threads)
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
        summary[engine.name].update(attempts=engine.attempts, tried=engine.tried, adopted=engine.adopted)
    meta = {"recording": str(recording), "session_id": source.session_id,
            "selector": str(selector_path) if selector_path else None, "model": model, "device": backend.device,
            "torch_threads": backend.torch.get_num_threads(),
            "config": asdict(config), "variants": {k: list(VARIANTS[k]) for k in variants},
            "prior_weight": PRIOR_WEIGHT, "arms": [a.action_id for a in ARMS], "summary": summary,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    result = evaluate_predictions(out / "predictions.csv", annotations, iou_threshold=0.5)
    (out / "evaluation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=Path)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--selector", type=Path, help="Selector not trained on this recording (learned variants)")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this recording")
    parser.add_argument("--model", default="yolo26n.pt")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--device", default="auto", help="auto, cpu or a CUDA index")
    parser.add_argument("--threads", type=int, help="CPU threads for PyTorch")
    parser.add_argument("--variants", help="Comma-separated subset of: " + ", ".join(VARIANTS))
    args = parser.parse_args()
    replay(args.recording, args.annotations, args.selector, args.output, model=args.model, imgsz=args.imgsz,
           device=args.device, threads=args.threads, variants=args.variants.split(",") if args.variants else None)
    print(f"done {args.output}", flush=True)

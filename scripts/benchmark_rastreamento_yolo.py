#!/usr/bin/env python3
"""Compara perfis BoT-SORT no mesmo trecho; não substitui avaliação de identidade real."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--modelo", type=Path, required=True)
    parser.add_argument("--tracker", nargs="+", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.video.is_file() or not args.modelo.is_file() or args.frames < 11:
        parser.error("Vídeo/peso ausente ou --frames deve ser >= 11 para aquecimento.")
    if any(not p.is_file() for p in args.tracker):
        parser.error("Arquivo de tracker não encontrado.")
    import cv2
    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA não está disponível")
    cap = cv2.VideoCapture(str(args.video))
    fps_source = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    output = {"video": str(args.video), "weights": str(args.modelo),
              "gpu": torch.cuda.get_device_name(0), "source_fps": fps_source,
              "imgsz": args.imgsz, "conf": args.conf, "ground_truth": None,
              "profiles": []}
    for tracker_path in args.tracker:
        model = YOLO(str(args.modelo))
        iterator = iter(model.track(source=str(args.video), stream=True, persist=True,
            tracker=str(tracker_path), device=0, quantize=16, imgsz=args.imgsz,
            conf=args.conf, verbose=False, save=False))
        ids = Counter()
        latencies = []
        peak = 0
        processed = 0
        while processed < args.frames:
            start = time.perf_counter()
            try:
                result = next(iterator)
            except StopIteration:
                break
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            processed += 1
            cows = [b for b in result.boxes if result.names[int(b.cls)] == "cow"]
            peak = max(peak, len(cows))
            for box in cows:
                if box.id is not None:
                    ids[int(box.id)] += 1
            if processed > 10:
                latencies.append(elapsed)
        del iterator
        torch.cuda.empty_cache()
        sorted_times = sorted(latencies)
        profile = {"tracker": str(tracker_path), "frames": processed,
            "warmup_excluded": min(10, processed), "peak_tracks_per_frame": peak,
            "unique_ids": len(ids), "ids_seen_ge_8_frames": sum(n >= 8 for n in ids.values()),
            "mean_full_frame_ms_after_warmup": sum(latencies) / len(latencies) if latencies else None,
            "p50_full_frame_ms_after_warmup": sorted_times[len(sorted_times)//2] if sorted_times else None,
            "pipeline_fps_decode_infer_track": 1000 * len(latencies) / sum(latencies) if latencies else None}
        output["profiles"].append(profile)
        print(json.dumps(profile), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Relatório: {args.output}", flush=True)


if __name__ == "__main__":
    main()

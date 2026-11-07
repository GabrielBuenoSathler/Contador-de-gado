#!/usr/bin/env python3
"""Mede latência YOLO aquecida em quadros iguais, com sincronização CUDA."""

import argparse
import json
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--models", nargs="+", required=True, metavar="NOME=CHECKPOINT")
    parser.add_argument("--imgsz", nargs="+", type=int, default=[512, 640])
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.video.is_file() or args.frames < 1 or any(n <= 0 for n in args.imgsz):
        parser.error("Verifique o vídeo, --frames e --imgsz.")
    models = []
    for item in args.models:
        name, sep, path = item.partition("=")
        if not sep or not name or not Path(path).is_file():
            parser.error(f"Modelo inválido ou ausente: {item}")
        models.append((name, Path(path)))

    import cv2
    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA não está disponível")
    torch.ones(8, device="cuda") @ torch.ones(8, device="cuda")
    torch.cuda.synchronize()
    cap = cv2.VideoCapture(str(args.video))
    frames = []
    while len(frames) < args.frames:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    fps_source = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if not frames:
        raise RuntimeError("Nenhum quadro pôde ser lido")

    report = {"video": str(args.video), "source_resolution": [width, height],
              "source_fps": fps_source, "sample_frames": len(frames),
              "gpu": torch.cuda.get_device_name(0), "conf": args.conf,
              "ground_truth": None, "comparisons": []}
    for name, weight in models:
        model = YOLO(str(weight))
        for imgsz in args.imgsz:
            # Aquecimento real excluído da média, mantendo cópia idêntica do trecho.
            for frame in frames[:min(8, len(frames))]:
                model.predict(frame, imgsz=imgsz, conf=args.conf, device=0,
                              quantize=16, verbose=False)
            torch.cuda.synchronize()
            timings = []
            detections = 0
            for frame in frames:
                torch.cuda.synchronize()
                start = time.perf_counter()
                result = model.predict(frame, imgsz=imgsz, conf=args.conf,
                                       device=0, quantize=16, verbose=False)[0]
                torch.cuda.synchronize()
                timings.append((time.perf_counter() - start) * 1000)
                detections += sum(1 for box in result.boxes
                                  if result.names[int(box.cls)] == "cow")
            result = {"model": name, "weights": str(weight), "imgsz": imgsz,
                      "frames": len(timings), "mean_inference_ms": sum(timings) / len(timings),
                      "p50_inference_ms": sorted(timings)[len(timings) // 2],
                      "inference_fps": 1000 * len(timings) / sum(timings),
                      "detections_total": detections,
                      "detections_per_frame": detections / len(timings)}
            report["comparisons"].append(result)
            print(json.dumps(result), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Relatório: {args.output}", flush=True)


if __name__ == "__main__":
    main()

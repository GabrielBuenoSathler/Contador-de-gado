#!/usr/bin/env python3
"""Avalia um checkpoint YOLO em val ou test e salva métricas em JSON."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ultralytics import YOLO


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--modelo", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--imgsz", type=int, default=768)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project", type=Path, default=Path("runs/val"))
    args = parser.parse_args(argv)
    if not args.data.is_file():
        parser.error(f"data.yaml não encontrado: {args.data}")
    if not args.modelo.is_file():
        parser.error(f"checkpoint não encontrado: {args.modelo}")
    inicio = time.perf_counter()
    modelo = YOLO(str(args.modelo))
    resultado = modelo.val(
        data=str(args.data.resolve()), split=args.split, imgsz=args.imgsz,
        batch=args.batch, device=args.device, plots=True, verbose=False,
        project=str(args.project.resolve()), name=args.modelo.stem + "_" + args.split,
    )
    elapsed = time.perf_counter() - inicio
    metrics = dict(resultado.results_dict)
    report = {
        "model": str(args.modelo.resolve()),
        "data": str(args.data.resolve()),
        "split": args.split,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "metrics": metrics,
        "elapsed_seconds": elapsed,
        "note": "MAE de contagem exige ground truth por imagem; mAP mede detecção.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

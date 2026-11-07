#!/usr/bin/env python3
"""Compara os detectores nas mesmas imagens, com COCO mAP e erro de contagem."""

import argparse
from collections import defaultdict
import json
from importlib.metadata import version
from pathlib import Path
import time

import yaml

from treinar_rfdetr import auditar_dataset


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0


def metricas_limiar(truth, predictions, threshold):
    """Matching por score, um objeto por predição, IoU >= 0,5."""
    tp = fp = fn = 0
    errors, counts = [], []
    for image_id, boxes in truth.items():
        detections = sorted((p for p in predictions[image_id] if p["score"] >= threshold),
                            key=lambda p: p["score"], reverse=True)
        remaining = set(range(len(boxes)))
        for prediction in detections:
            best = max(remaining, key=lambda j: iou(prediction["xyxy"], boxes[j]), default=None)
            if best is not None and iou(prediction["xyxy"], boxes[best]) >= 0.5:
                tp += 1
                remaining.remove(best)
            else:
                fp += 1
        fn += len(remaining)
        errors.append(len(detections) - len(boxes))
        counts.append((len(detections), len(boxes)))
    n = len(errors)
    return dict(precision=tp / (tp + fp) if tp + fp else 0,
                recall=tp / (tp + fn) if tp + fn else 0,
                count_mae=sum(abs(e) for e in errors) / n,
                count_bias=sum(errors) / n,
                peak_count_error=max(c[0] for c in counts) - max(c[1] for c in counts),
                tp=tp, fp=fp, fn=fn)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--yolo", required=True, type=Path)
    parser.add_argument("--rfdetr", required=True, type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if not 0 <= args.threshold <= 1 or args.resolution <= 0 or args.resolution % 32:
        parser.error("Limiar deve estar em [0, 1]; resolução deve ser múltipla positiva de 32.")
    if not args.yolo.is_file() or not args.rfdetr.is_file():
        parser.error("Informe pesos existentes dos dois modelos.")
    if args.output.exists():
        parser.error("A saída já existe; escolha outra pasta.")
    audit = auditar_dataset(args.data)
    import torch
    from PIL import Image
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from rfdetr import RFDETR
    from ultralytics import YOLO

    torch.set_num_threads(4)
    config = yaml.safe_load(args.data.read_text())
    root = Path(config.get("path", "."))
    if not root.is_absolute():
        root = args.data.resolve().parent / root
    paths = sorted(p for p in (root / "images" / args.split).rglob("*")
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})
    images, truth, annotations = [], {}, []
    for image_id, path in enumerate(paths, 1):
        with Image.open(path) as im:
            w, h = im.size
        images.append(dict(id=image_id, file_name=path.name, width=w, height=h))
        label = root / "labels" / args.split / path.relative_to(root / "images" / args.split).with_suffix(".txt")
        truth[image_id] = []
        for line in label.read_text().strip().splitlines():
            _, x, y, bw, bh = map(float, line.split())
            x1, y1, bw, bh = (x - bw / 2) * w, (y - bh / 2) * h, bw * w, bh * h
            truth[image_id].append([x1, y1, x1 + bw, y1 + bh])
            annotations.append(dict(id=len(annotations) + 1, image_id=image_id, category_id=0,
                                    bbox=[x1, y1, bw, bh], area=bw * bh, iscrowd=0))
    gt = COCO()
    gt.dataset = dict(info={}, images=images, annotations=annotations,
                      categories=[dict(id=0, name="cow")])
    gt.createIndex()
    args.output.mkdir(parents=True)
    report = dict(audit=audit, split=args.split, resolution=args.resolution,
                  threshold=args.threshold, map_score_floor=0.001, max_dets=300,
                  hardware=torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu",
                  torch=torch.__version__, cuda=torch.version.cuda,
                  versions={name: version(name) for name in ("rfdetr", "ultralytics", "pycocotools")}, models={})
    for kind, weights in (("yolo", args.yolo), ("rfdetr", args.rfdetr)):
        if kind == "yolo":
            model = YOLO(str(weights))
            cow = next(k for k, v in model.names.items() if v == "cow")

            def predict(im):
                boxes = model.predict(im, imgsz=args.resolution, device="0" if args.device == "cuda" else "cpu",
                                      conf=0.001, classes=[cow], max_det=300, rect=False, verbose=False)[0].boxes
                return [(b, float(s)) for b, s in zip(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist())]
        else:
            model = RFDETR.from_checkpoint(str(weights), device=args.device)

            def predict(im):
                result = model.predict(im, threshold=0.001, shape=(args.resolution, args.resolution))
                return [(b.tolist(), float(s)) for b, s, c in zip(result.xyxy, result.confidence, result.class_id) if c == 0]

        with Image.open(paths[0]) as im:
            warmup = im.convert("RGB")
        for _ in range(5):
            predict(warmup)
        predictions, coco, elapsed = defaultdict(list), [], 0.0
        for image_id, path in enumerate(paths, 1):
            with Image.open(path) as im:
                im = im.convert("RGB")
            if args.device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            detections = predict(im)
            if args.device == "cuda":
                torch.cuda.synchronize()
            elapsed += time.perf_counter() - start
            for box, score in detections:
                predictions[image_id].append(dict(xyxy=box, score=score))
                x1, y1, x2, y2 = box
                coco.append(dict(image_id=image_id, category_id=0, bbox=[x1, y1, x2 - x1, y2 - y1], score=score))
        if coco:
            evaluation = COCOeval(gt, gt.loadRes(coco), "bbox")
            evaluation.params.maxDets = [1, 10, 300]
            evaluation.evaluate()
            evaluation.accumulate()
            # Precision tensor: IoU x recall x category x area x maxDets.
            precision = evaluation.eval["precision"][:, :, :, 0, -1]
            ap = float(precision[precision >= 0].mean())
            p50 = precision[0]
            ap50 = float(p50[p50 >= 0].mean())
        else:
            ap = ap50 = 0.0
        metrics = dict(weights=str(weights.resolve()), map50=ap50, map50_95=ap,
                       **metricas_limiar(truth, predictions, args.threshold),
                       inference_fps=len(paths) / elapsed, images=len(paths),
                       timing="API de inferência após 5 aquecimentos, CUDA sincronizado; exclui leitura de imagem")
        report["models"][kind] = metrics
        (args.output / f"predictions_{kind}.json").write_text(json.dumps(coco))
        (args.output / "comparacao.json").write_text(json.dumps(report, indent=2))
        print(json.dumps({kind: metrics}, indent=2), flush=True)
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

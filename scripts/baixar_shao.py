#!/usr/bin/env python3
"""Baixa o dataset UAV de Shao e converte suas caixas para YOLO.

O Dataset2 permanece em ``test``. Os voos do Dataset1 são separados por voo
entre ``train`` e ``val``; quadros do mesmo voo nunca são divididos.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://bird.nae-lab.org/cattle"
FILES = {
    "dataset1": (f"{BASE}/Dataset1.zip", f"{BASE}/dataset1_annotation.txt"),
    "dataset2": (f"{BASE}/Dataset2.zip", f"{BASE}/dataset2_annotation.txt"),
}


def progress(prefix: str, current: int, total: int) -> None:
    if not total:
        print(f"\r{prefix}: {current / 1024**2:,.1f} MiB", end="", flush=True)
        return
    width = 30
    ratio = current / total if total else 0
    filled = int(width * min(ratio, 1))
    print(f"\r{prefix} [{'#' * filled}{'-' * (width-filled)}] {ratio*100:6.2f}%", end="", flush=True)
    if total and current >= total:
        print()


def download(url: str, path: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "gado-identifier/0.1"})
    with urllib.request.urlopen(request) as response, path.open("wb") as out:
        total = int(response.headers.get("Content-Length", "0"))
        current = 0
        while chunk := response.read(1024 * 1024):
            out.write(chunk)
            current += len(chunk)
            progress("download", current, total)
    if not total:
        print(f"download concluído ({current / 1024**2:.1f} MiB)")


def parse_annotations(path: Path) -> dict[str, list[tuple[int, int, int, int]]]:
    result: dict[str, list[tuple[int, int, int, int]]] = {}
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in lines[1:]:
        fields = line.replace("\t", " ").split()
        if len(fields) < 2:
            continue
        image, number = fields[0], int(fields[1])
        values = fields[2:]
        boxes = []
        for index in range(number):
            x, y, width, height = map(int, values[index * 7:index * 7 + 4])
            boxes.append((x, y, width, height))
        result[image.replace("\\", "/")] = boxes
    return result


def split_for_flight(flight: str, dataset: str) -> str:
    if dataset == "dataset2":
        return "test"
    value = int(hashlib.sha256(flight.encode()).hexdigest()[:8], 16) % 10
    return "train" if value < 8 else "val"


def process(dataset: str, root: Path, annotations: dict, output: Path, keep_negatives: bool) -> dict:
    image_paths = [p for p in root.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    images = {str(p.relative_to(root)).replace("\\", "/"): p for p in image_paths}
    summary = {split: {"images": 0, "boxes": 0} for split in ("train", "val", "test")}
    for index, (relative, boxes) in enumerate(sorted(annotations.items()), 1):
        image = next((p for key, p in images.items() if key.endswith(relative)), None)
        if image is None or (not boxes and not keep_negatives):
            continue
        flight = Path(relative).parts[0] if len(Path(relative).parts) > 1 else dataset
        split = split_for_flight(flight, dataset)
        stem = f"shao_{dataset}_{hashlib.sha1(relative.encode()).hexdigest()[:12]}"
        out_image = output / "images" / split / f"{stem}{image.suffix.lower()}"
        out_label = output / "labels" / split / f"{stem}.txt"
        out_image.parent.mkdir(parents=True, exist_ok=True)
        out_label.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image, out_image)
        import cv2
        frame = cv2.imread(str(image))
        if frame is None:
            continue
        height, width = frame.shape[:2]
        labels = []
        for x, y, box_w, box_h in boxes:
            labels.append(f"0 {(x + box_w/2)/width:.6f} {(y + box_h/2)/height:.6f} {box_w/width:.6f} {box_h/height:.6f}")
        out_label.write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")
        summary[split]["images"] += 1
        summary[split]["boxes"] += len(labels)
        progress(f"{dataset} imagens", index, len(annotations))
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destino", type=Path, required=True)
    parser.add_argument("--keep-negatives", action="store_true")
    args = parser.parse_args(argv)
    args.destino.mkdir(parents=True, exist_ok=False)
    report = {}
    with tempfile.TemporaryDirectory(prefix="shao-") as temp:
        temp_root = Path(temp)
        for dataset, (image_url, annotation_url) in FILES.items():
            archive = temp_root / f"{dataset}.zip"
            annotation_file = temp_root / f"{dataset}.txt"
            print(f"Baixando {dataset}: {image_url}")
            download(image_url, archive)
            download(annotation_url, annotation_file)
            extracted = temp_root / dataset
            extracted.mkdir()
            with zipfile.ZipFile(archive) as zipped:
                zipped.extractall(extracted)
            annotations = parse_annotations(annotation_file)
            report[dataset] = process(dataset, extracted, annotations, args.destino, args.keep_negatives)
    (args.destino / "data.yaml").write_text(f"path: {args.destino.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames: [cow]\n", encoding="utf-8")
    import json
    (args.destino / "download_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

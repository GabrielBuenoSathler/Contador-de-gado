#!/usr/bin/env python3
"""Combina datasets YOLO existentes em uma versão nova, sem apagar originais."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--waid", type=Path, default=Path("dados/dataset/cattle_full"))
    p.add_argument("--base", type=Path, default=Path("dados/dataset/cattle_yolo_kaggle_v2"))
    p.add_argument("--destino", type=Path, default=Path("dados/dataset/cattle_combined_v1"))
    args = p.parse_args(argv)
    args.destino.mkdir(parents=True, exist_ok=False)
    seen = {}
    summary = {s: {"images": 0, "boxes": 0} for s in ("train", "val", "test")}
    duplicates = []
    sources = [("waid", args.waid), ("icaerus_kaggle", args.base)]
    for source, root in sources:
        for split in ("train", "val", "test"):
            image_root = root / "images" / split
            label_root = root / "labels" / split
            if not image_root.exists():
                continue
            images = sorted(x for x in image_root.rglob("*") if x.suffix.lower() in EXTS)
            for index, image in enumerate(images, 1):
                key = digest(image)
                if key in seen:
                    duplicates.append({"source": str(image), "duplicate_of": seen[key]})
                    continue
                seen[key] = str(image)
                label = label_root / f"{image.stem}.txt"
                relative = image.relative_to(image_root)
                stem = f"{source}_{hashlib.sha1(str(relative).encode()).hexdigest()[:14]}"
                out_image = args.destino / "images" / split / f"{stem}{image.suffix.lower()}"
                out_label = args.destino / "labels" / split / f"{stem}.txt"
                out_image.parent.mkdir(parents=True, exist_ok=True)
                out_label.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(image, out_image)
                content = label.read_text(encoding="utf-8") if label.exists() else ""
                out_label.write_text(content, encoding="utf-8")
                summary[split]["images"] += 1
                summary[split]["boxes"] += sum(bool(line.strip()) for line in content.splitlines())
                print(f"\r{source}/{split}: {index}/{len(images)}", end="", flush=True)
            if images:
                print()
    (args.destino / "data.yaml").write_text(f"path: {args.destino.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames: [cow]\n", encoding="utf-8")
    manifest = {"status": "combined_pending_review", "sources": [str(x[1]) for x in sources], "summary": summary, "exact_duplicates_excluded": duplicates}
    (args.destino / "manifesto.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Cria splits mistos e reproduzíveis para o dataset combinado."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def split_waid(key: str) -> str:
    value = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 100
    return "train" if value < 70 else "val" if value < 85 else "test"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origem", type=Path, default=Path("dados/dataset/cattle_combined_v1"))
    parser.add_argument("--destino", type=Path, default=Path("dados/dataset/cattle_combined_v2"))
    args = parser.parse_args(argv)
    args.destino.mkdir(parents=True, exist_ok=False)
    summary = {s: {"images": 0, "positive_images": 0, "boxes": 0, "sources": {}} for s in ("train", "val", "test")}
    for old_split in ("train", "val", "test"):
        image_root = args.origem / "images" / old_split
        label_root = args.origem / "labels" / old_split
        for image in sorted(image_root.glob("*")):
            if image.suffix.lower() not in EXTS:
                continue
            source = "waid" if image.name.startswith("waid_") else "icaerus_kaggle"
            split = split_waid(image.name) if source == "waid" else old_split
            label = label_root / f"{image.stem}.txt"
            relative = image.name
            out_image = args.destino / "images" / split / image.name
            out_label = args.destino / "labels" / split / f"{image.stem}.txt"
            out_image.parent.mkdir(parents=True, exist_ok=True)
            out_label.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, out_image)
            content = label.read_text(encoding="utf-8") if label.exists() else ""
            out_label.write_text(content, encoding="utf-8")
            stats = summary[split]
            stats["images"] += 1
            stats["positive_images"] += bool(content.strip())
            stats["boxes"] += sum(bool(line.strip()) for line in content.splitlines())
            stats["sources"][source] = stats["sources"].get(source, 0) + 1
    (args.destino / "data.yaml").write_text(f"path: {args.destino.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames: [cow]\n", encoding="utf-8")
    manifest = {
        "status": "rebalanced_pending_review",
        "source": str(args.origem.resolve()),
        "summary": summary,
        "split_policy": "ICAERUS/Kaggle kept in original split; WAID assigned deterministically 70/15/15 by converted image key.",
        "limitation": "WAID converted files do not preserve original flight/group metadata; WAID splits are image-level and require group metadata for a strict independent evaluation.",
    }
    (args.destino / "manifesto.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

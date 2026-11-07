#!/usr/bin/env python3
"""Importa as caixas rotacionadas oficiais do Cows2021 como rascunhos YOLO.

Preserva os splits publicados, os arquivos originais e a licença não comercial.
Pode criar uma nova versão combinada, sem modificar a base ou iniciar treino.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw

SOURCE = "https://data.bris.ac.uk/data/dataset/4vnrca7qw1642qlwxjadp87h7"
ARCHIVE = "https://data.bris.ac.uk/datasets/tar/4vnrca7qw1642qlwxjadp87h7.zip"
LICENSE = "https://www.nationalarchives.gov.uk/doc/non-commercial-government-licence/version/2/"
SPLITS = {"train": ("Train", "train"), "val": ("Train", "val"), "test": ("Test", "val")}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def link_copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def rotated_to_yolo(cx, cy, width, height, angle, image_width, image_height):
    values = (cx, cy, width, height, angle, image_width, image_height)
    if not all(math.isfinite(v) for v in values) or min(width, height, image_width, image_height) <= 0:
        raise ValueError("Caixa/dimensões não finitas ou não positivas")
    ex = (abs(width * math.cos(angle)) + abs(height * math.sin(angle))) / 2
    ey = (abs(width * math.sin(angle)) + abs(height * math.cos(angle))) / 2
    x1, y1 = max(0.0, cx - ex), max(0.0, cy - ey)
    x2, y2 = min(float(image_width), cx + ex), min(float(image_height), cy + ey)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Caixa fora da imagem")
    return ((x1 + x2) / (2 * image_width), (y1 + y2) / (2 * image_height),
            (x2 - x1) / image_width, (y2 - y1) / image_height)


def summary(records):
    return {split: dict(images=sum(r["split"] == split for r in records),
                        boxes=sum(r["boxes"] for r in records if r["split"] == split))
            for split in SPLITS}


def data_yaml(root):
    (root / "data.yaml").write_text(
        f"path: {root.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: cow\n")


def contact_sheet(root, records):
    chosen = []
    for split in SPLITS:
        rows = [r for r in records if r["split"] == split]
        if rows:
            chosen.extend(rows[round(i * (len(rows) - 1) / 3)] for i in range(4))
    canvas = Image.new("RGB", (1600, 3 * 260), "#202020")
    draw = ImageDraw.Draw(canvas)
    for index, record in enumerate(chosen):
        image = Image.open(root / record["image"]).convert("RGB")
        overlay = ImageDraw.Draw(image)
        for line in (root / record["draft_label"]).read_text().splitlines():
            _, x, y, w, h = map(float, line.split())
            overlay.rectangle(((x-w/2)*image.width, (y-h/2)*image.height,
                               (x+w/2)*image.width, (y+h/2)*image.height), outline="red", width=3)
        image.thumbnail((400, 225))
        x, y = index % 4 * 400, index // 4 * 260
        canvas.paste(image, (x, y))
        draw.text((x+5, y+229), f'{record["split"]}: {record["stem"]} | {record["boxes"]} cows', fill="white")
    canvas.save(root / "contact_sheet.jpg", quality=92)


def import_dataset(root):
    root = root.resolve()
    if (root / "manifesto.json").exists():
        raise ValueError("A versão já foi importada; escolha outro destino")
    if not (root / "sources/download_complete.json").exists():
        raise ValueError("Download oficial ainda não terminou")
    source = root / "sources/Detection_and_localisation"
    records, skipped_points, clipped, source_counts = [], 0, 0, {}
    for split, (part, image_folder) in SPLITS.items():
        coco = json.loads((source / part / "annotations" / f"instances_{image_folder}.json").read_text())
        if not all(c.get("supercategory") == "cow" for c in coco["categories"]):
            raise ValueError("Categorias inesperadas no Cows2021")
        expected = Counter(a["image_id"] for a in coco["annotations"])
        annotations_by_image = defaultdict(list)
        for annotation in coco["annotations"]:
            annotations_by_image[annotation["image_id"]].append(annotation)
        source_counts[split] = dict(images=len(coco["images"]), boxes=len(coco["annotations"]))
        for item in coco["images"]:
            image = source / part / "images" / image_folder / item["file_name"]
            annotation = image.with_suffix(".xml")
            tree = ET.parse(annotation).getroot() if annotation.exists() else None
            width, height = item["width"], item["height"]
            with Image.open(image) as original:
                if original.size != (width, height):
                    raise ValueError(f"Dimensões divergentes: {image}")
                original.verify()
            if tree is not None and (int(tree.findtext("size/width")), int(tree.findtext("size/height"))) != (width, height):
                raise ValueError(f"Dimensões XML divergentes: {annotation}")
            boxes = []
            rotated_boxes = []
            for obj in tree.findall("object") if tree is not None else []:
                if obj.findtext("name") != "cow":
                    skipped_points += 1
                    continue
                box = obj.find("robndbox")
                if box is None:
                    raise ValueError(f"Caixa cow sem robndbox: {annotation}")
                rotated_boxes.append([float(box.findtext(k)) for k in ("cx", "cy", "w", "h", "angle")])
            if tree is None:
                for entry in annotations_by_image[item["id"]]:
                    if entry["category_id"] != 1 or len(entry["bbox"]) != 5:
                        raise ValueError("Categoria/caixa COCO inesperada")
                    x, y, bw, bh, angle = entry["bbox"]
                    rotated_boxes.append((x+bw/2, y+bh/2, bw, bh, angle))
            for cx, cy, bw, bh, angle in rotated_boxes:
                ex = (abs(bw*math.cos(angle)) + abs(bh*math.sin(angle))) / 2
                ey = (abs(bw*math.sin(angle)) + abs(bh*math.cos(angle))) / 2
                clipped += int(cx-ex < 0 or cy-ey < 0 or cx+ex > width or cy+ey > height)
                boxes.append(rotated_to_yolo(cx, cy, bw, bh, angle, width, height))
            if len(boxes) != expected[item["id"]]:
                raise ValueError(f"Número de caixas XML/JSON divergente: {annotation}")
            filename = (tree.findtext("filename") or "unknown") if tree is not None else "unknown"
            date = re.search(r"20\d\d-\d\d-\d\d", filename)
            block = (tree.findtext("folder") or "unknown_block") if tree is not None else "unknown_block"
            group = f'cows2021/{date.group() if date else "unknown_date"}/{block}'
            stem = "cows2021_" + image.stem
            relative = Path("images") / split / (stem + image.suffix.lower())
            records.append(dict(stem=stem, image=str(relative), split=split, group=group,
                width=width, height=height, boxes=len(boxes), sha256=sha256(image),
                source=str(image.relative_to(root)), source_annotation=str(annotation.relative_to(root)) if tree is not None else
                    str((source / part / "annotations" / f"instances_{image_folder}.json").relative_to(root)),
                original_frame=filename, original_image_id=item["id"], reviewed=False, reviewed_by=None,
                annotation_origin="official_rotated_xml_to_axis_aligned_yolo" if tree is not None else "official_rotated_coco_to_axis_aligned_yolo",
                annotation_scope="torso_excluding_head_neck_legs_tail", _boxes=boxes))
        print(f'Validated {split}: {source_counts[split]}', flush=True)
    # Prefer held-out images when the same bytes occur in multiple source splits.
    seen, curated, duplicates = {}, [], []
    priority = {"test": 0, "val": 1, "train": 2}
    for record in sorted(records, key=lambda r: (priority[r["split"]], r["stem"])):
        boxes = record.pop("_boxes")
        if record["sha256"] in seen:
            duplicates.append(dict(image=record["source"], split=record["split"], duplicate_of=seen[record["sha256"]]))
            continue
        seen[record["sha256"]] = record["image"]
        image_target = root / record["image"]
        link_copy(root / record["source"], image_target)
        label = "".join("0 " + " ".join(f"{v:.10f}" for v in b) + "\n" for b in boxes)
        draft = Path("draft_labels") / record["group"] / (record["stem"] + ".txt")
        (root / draft).parent.mkdir(parents=True, exist_ok=True)
        (root / draft).write_text(label)
        target = root / "labels" / record["split"] / (record["stem"] + ".txt")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(label)
        record["draft_label"] = str(draft)
        curated.append(record)
    for split in SPLITS:
        for kind in ("images", "labels"):
            (root / kind / split).mkdir(parents=True, exist_ok=True)
    groups = defaultdict(set)
    for r in curated:
        groups[r["group"]].add(r["split"])
    overlap = {g: sorted(s) for g, s in groups.items() if len(s) > 1}
    manifest = dict(status="supplied_annotations_pending_review", training_ready=False,
        training_blockers=["human_annotation_review_required", "torso_boxes_need_alignment_with_whole_animal_annotations"],
        annotation_scope="torso_excluding_head_neck_legs_tail", source=SOURCE, repository="https://github.com/Wormgit/Cows2021",
        license="Non-Commercial Government Licence v2.0", license_url=LICENSE, use_restriction="non-commercial",
        split_policy="Publisher splits retained; exact duplicates prefer test, then val, then train.",
        evaluation_limitation="Same barn/herd; official splits are not independent farms or flights.",
        groups_crossing_official_splits=overlap, source_summary=source_counts, summary=summary(curated),
        excluded_exact_duplicates=duplicates, skipped_non_cow_points=skipped_points,
        rotated_boxes_clipped_to_image=clipped, reviewed_images=0, records=curated)
    write_json(root / "manifesto.json", manifest)
    data_yaml(root)
    provenance = dict(source_page=SOURCE, repository=manifest["repository"], creator="Campbell, Burghardt, Gao, Andrew, Dowsey",
        license_page=LICENSE, declared_license=manifest["license"], download_url=ARCHIVE,
        access_date=datetime.now(timezone.utc).date().isoformat(), local_file=str(root / "sources"),
        note="Detection subset only; archive member CRC32 verified; per-image SHA256 in manifesto.json.")
    mirror = root / "sources/mirror_import_report.json"
    if mirror.exists():
        metadata = json.loads(mirror.read_text())
        provenance.update(mirror_page=metadata["mirror_page"], mirror_download_url=metadata["mirror_url"],
                          mirror_integrity=metadata["integrity"])
    (root / "sources.jsonl").write_text(json.dumps(provenance) + "\n")
    contact_sheet(root, curated)
    (root / "README.md").write_text(
        "# Cows2021 detection — supplied annotations pending review\n\n"
        "Original images and supplied annotation files are preserved in sources/. Rotated torso boxes are converted "
        "to enclosing axis-aligned boxes and clipped to image bounds; head points are excluded. "
        "Class 0 is cow. Published splits are retained; byte duplicates are excluded from the curated "
        "subset and recorded in manifesto.json. Torso labels exclude the head, neck, legs and tail; "
        "align this policy with the pasture dataset before joint training. This is indoor, top-down footage of the same herd, "
        "not an independent aerial pasture benchmark.\n\n"
        "Licence: Non-Commercial Government Licence v2.0. See sources.jsonl.\n\n"
        "Labels in draft_labels/ and labels/ are supplied annotations, not confirmed human-reviewed labels. "
        "Correct labels under reviewed_labels/GROUP/ and record actual reviewed/reviewed_by evidence "
        "before training. training_ready is false. No model was trained by this import.\n")
    print(json.dumps({"summary": manifest["summary"], "exact_duplicates": len(duplicates), "clipped_boxes": clipped}, indent=2))
    return manifest


def combine(base, source, output):
    base, source, output = base.resolve(), source.resolve(), output.resolve()
    if output.exists():
        raise ValueError("Destino combinado já existe; use uma nova versão")
    imported = json.loads((source / "manifesto.json").read_text())
    output.mkdir(parents=True)
    records, hashes, excluded = [], {}, []
    for split in ("test", "val", "train"):
        for image in sorted((base / "images" / split).iterdir()):
            if not image.is_file():
                continue
            label = base / "labels" / split / (image.stem + ".txt")
            if not label.is_file():
                raise ValueError(f"Rótulo ausente na base: {image}")
            relative = Path("images") / split / image.name
            link_copy(image, output / relative)
            # Labels are copied to keep future reviews isolated from the original version.
            target = output / "labels" / split / label.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(label, target)
            digest = sha256(image)
            hashes[digest] = str(relative)
            with Image.open(image) as original:
                width, height = original.size
            if sha256(label) != sha256(target):
                raise ValueError(f"Rótulo da base alterado na cópia: {label}")
            records.append(dict(stem=image.stem, image=str(relative), split=split, width=width, height=height,
                group="existing_base/unknown", boxes=sum(bool(line.strip()) for line in label.read_text().splitlines()), sha256=digest,
                annotation_origin="existing_base", reviewed=False, reviewed_by=None))
    base_count = len(records)
    for record in imported["records"]:
        if record["sha256"] in hashes:
            excluded.append(dict(image=record["image"], duplicate_of=hashes[record["sha256"]]))
            continue
        relative = Path(record["image"])
        if (output / relative).exists():
            raise ValueError(f"Colisão de nomes: {relative}")
        link_copy(source / relative, output / relative)
        label = Path("labels") / record["split"] / (record["stem"] + ".txt")
        (output / label).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / label, output / label)
        draft = Path(record["draft_label"])
        (output / draft).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / draft, output / draft)
        records.append({**record, "source_dataset": str(source)})
        hashes[record["sha256"]] = record["image"]
    data_yaml(output)
    write_json(output / "manifesto.json", dict(status="merged_draft_pending_review", training_ready=False,
        training_blockers=imported.get("training_blockers", ["human_annotation_review_required"]),
        added_annotation_scope=imported.get("annotation_scope"),
        base_dataset=str(base), added_dataset=str(source),
        base_manifest_sha256=sha256(base / "manifesto.json"), base_images_preserved=base_count,
        existing_splits_preserved=True, license_restriction="Cows2021 portion: non-commercial only",
        split_policy=imported["split_policy"], evaluation_limitations=[imported["evaluation_limitation"],
            "Existing base split/group limitations are inherited; base images were not repartitioned."],
        summary=summary(records), excluded_cross_dataset_duplicates=excluded, records=records))
    shutil.copy2(source / "sources.jsonl", output / "sources.jsonl")
    (output / "README.md").write_text(
        f"# Combined cattle dataset with Cows2021 (draft)\n\nBase: {base}\n\nAdded: {source}\n\n"
        "Existing base images, labels and splits are preserved. Cows2021 uses its published splits. "
        "Cows2021 is non-commercial only and consists of indoor imagery. All source limitations "
        "continue to apply. Training readiness is false pending annotation review.\n")
    print("COMBINED", json.dumps(summary(records)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destino", type=Path, required=True)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--combinado", type=Path)
    args = parser.parse_args()
    if bool(args.base) != bool(args.combinado):
        parser.error("--base e --combinado devem ser usados juntos")
    import_dataset(args.destino)
    if args.base:
        combine(args.base, args.destino, args.combinado)


if __name__ == "__main__":
    main()

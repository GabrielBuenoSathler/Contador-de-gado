#!/usr/bin/env python3
"""Mescla anotações fornecidas pelo Kaggle como rascunho, preservando a avaliação."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile

from PIL import Image
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from treinar_rfdetr import auditar_dataset

SOURCE = "https://www.kaggle.com/datasets/magnusmakgasane/cattle-detection-in-aerial-imagery"
ORIGIN = "https://zindi.world/competitions/agricultural-intelligence-adaptive-cattle-detection-in-aerial-imagery"
GROUP = "kaggle_aerial_v1/unknown_flights"


def converter_caixa(row):
    if row["Class"].strip().lower() != "cattle":
        raise ValueError(f"Classe inesperada: {row['Class']}")
    x1, y1, x2, y2 = (float(row[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in (x1, y1, x2, y2)):
        raise ValueError("Coordenada não finita ou fora de [0,1]")
    if x2 < x1 or y2 < y1:
        raise ValueError("Caixa invertida")
    if x2 == x1 or y2 == y1:
        return None
    return (x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1


def salvar_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def mesclar(data, archive, output, inspection=None):
    data, archive, output = data.resolve(), archive.resolve(), output.resolve()
    if output.exists():
        raise ValueError("Destino já existe. Use uma nova versão.")
    audit = auditar_dataset(data)
    cfg = yaml.safe_load(data.read_text())
    base = Path(cfg.get("path", "."))
    if not base.is_absolute():
        base = data.parent / base
    base = base.resolve()
    old = json.loads((base / "manifesto.json").read_text())
    records = deepcopy(old["records"])
    boxes, invalid = defaultdict(list), []
    with ZipFile(archive) as z:
        if len(z.namelist()) != len(set(z.namelist())):
            raise ValueError("Arquivo ZIP com nomes repetidos")
        train = {}
        tests = []
        for name in z.namelist():
            p = Path(name)
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            if name.startswith("train_images/"):
                if p.stem in train:
                    raise ValueError(f"Imagem ambígua: {p.stem}")
                train[p.stem] = name
            elif name.startswith("test_images/"):
                tests.append(name)
        rows = list(csv.DictReader(io.StringIO(z.read("Train.csv").decode("utf-8-sig"))))
        ids = set()
        for line, row in enumerate(rows, 2):
            ids.add(row["ID"])
            converted = converter_caixa(row)
            if converted is None:
                invalid.append(dict(line=line, original_row=row, reason="zero_area"))
            else:
                boxes[row["ID"]].append(converted)
        if ids != set(train) or set(boxes) != ids:
            raise ValueError("Imagens/anotações divergentes ou imagem sem caixas válidas")
        # Confira tudo antes de criar o destino. Os originais permanecem intactos.
        output.mkdir(parents=True, exist_ok=False)
        for split in ("train", "val", "test"):
            for kind in ("images", "labels"):
                (output/kind/split).mkdir(parents=True)
        sources = output / "sources"
        sources.mkdir()
        shutil.copyfile(archive, sources/"kaggle_aerial_v1.zip")
        for name in ("Train.csv", "Test.csv", "VariableDefinitions.txt", "SampleSubmission.csv"):
            if name in z.namelist():
                (sources/name).write_bytes(z.read(name))
        hashes, duplicates = {}, []
        for record in records:
            split, stem = record["split"], record["stem"]
            matches = list((base/"images"/split).glob(stem+".*"))
            if len(matches) != 1:
                raise ValueError(f"Imagem original ambígua: {stem}")
            image = matches[0]
            relative = Path("images")/split/image.name
            shutil.copyfile(image, output/relative)
            shutil.copyfile(base/"labels"/split/(stem+".txt"), output/"labels"/split/(stem+".txt"))
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            hashes[digest] = str(relative)
            with Image.open(image) as im:
                record.update(image=str(relative), width=im.width, height=im.height)
            record["annotation_origin"] = "existing_dataset"
        draft = output/"draft_labels"/GROUP
        draft.mkdir(parents=True)
        added = []
        for key, name in sorted(train.items()):
            content = z.read(name)
            digest = hashlib.sha256(content).hexdigest()
            if digest in hashes:
                duplicates.append(dict(archive_member=name, duplicate_of=hashes[digest]))
                continue
            stem = "kaggle_v1_"+key
            relative = Path("images/train")/(stem+Path(name).suffix.lower())
            if (output/relative).exists() or (output/"labels/train"/(stem+".txt")).exists():
                raise ValueError(f"Colisão de nomes: {stem}")
            (output/relative).write_bytes(content)
            hashes[digest] = str(relative)
            label = "".join("0 " + " ".join(f"{v:.10f}" for v in box) + "\n" for box in boxes[key])
            (output/"labels/train"/(stem+".txt")).write_text(label)
            (draft/(stem+".txt")).write_text(label)
            with Image.open(io.BytesIO(content)) as im:
                width, height = im.size
            added.append(dict(source=SOURCE, archive_member=name, source_image_id=key,
                stem=stem, image=str(relative), group=GROUP, split="train", boxes=len(boxes[key]),
                width=width, height=height, sha256=digest, annotation_origin="supplied_csv_unverified",
                reviewed=False, reviewed_by=None))
        records.extend(added)
    summary = {s: dict(images=sum(r["split"]==s for r in records),
        positive_images=sum(r["split"]==s and r["boxes"]>0 for r in records),
        boxes=sum(r["boxes"] for r in records if r["split"]==s)) for s in ("train", "val", "test")}
    # Verificação byte a byte de imagens e rótulos da base, incluindo val/test.
    for record in old["records"]:
        split, stem = record["split"], record["stem"]
        for kind in ("images", "labels"):
            for original in (base/kind/split).glob(stem+".*"):
                if hashlib.sha256(original.read_bytes()).digest() != hashlib.sha256((output/kind/split/original.name).read_bytes()).digest():
                    raise ValueError(f"Arquivo original alterado: {original}")
    manifest = deepcopy(old)
    manifest.update(status="merged_draft_pending_review", training_ready=False,
        max_side=None, preprocessing={"existing_dataset_max_side":old.get("max_side"),
                                      "kaggle_images":"original_resolution"},
        training_blockers=["new_annotations_need_human_review", "source_license_discrepancy"],
        created_at=datetime.now(timezone.utc).isoformat(), base_dataset=str(data),
        base_manifest_sha256=audit["manifest_sha256"], records=records,
        groups={**old["groups"], GROUP:"train"}, summary=summary)
    salvar_json(output/"manifesto.json", manifest)
    new_cfg = {**cfg, "path":str(output)}
    (output/"data.yaml").write_text(yaml.safe_dump(new_cfg, sort_keys=False))
    provenance = dict(source_page=SOURCE, creator="magnusmakgasane", version=1,
        license_page=SOURCE, declared_license="Apache-2.0", possible_original_source=ORIGIN,
        original_source_license="CC-BY-SA-4.0", license_status="discrepancy_needs_verification",
        download_url=SOURCE.replace("/datasets/", "/api/v1/datasets/download/")+"?datasetVersionNumber=1",
        accessed_at=datetime.now(timezone.utc).date().isoformat(),
        local_file=str(sources/"kaggle_aerial_v1.zip"),
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
    (output/"sources.jsonl").write_text(json.dumps(provenance)+"\n")
    if inspection:
        for name in ("audit.json", "annotated_samples.jpg", "README.md"):
            if (inspection/name).is_file():
                shutil.copyfile(inspection/name, sources/("inspection_"+name))
    report = dict(summary=summary, added_images=len(added), added_boxes=sum(r["boxes"] for r in added),
        reviewed_new_images=0, excluded_zero_area_rows=invalid, excluded_exact_duplicates=duplicates,
        excluded_unlabeled_kaggle_test_images=len(tests),
        originals_verified_byte_identical=True, original_evaluation_splits_preserved=True,
        new_source_assigned_only_to_train=True, training_ready=False,
        note="Similar-image flags require visual review. No similarity-based automatic deletions.")
    salvar_json(output/"merge_report.json", report)
    (output/"README.md").write_text(
        "# Versioned cattle dataset merge (draft)\n\n"
        "The original dataset and its validation/test splits are preserved byte-for-byte. "
        "Kaggle train images are grouped together in train. Its 99 unlabeled test images "
        "are retained only in the source archive. Seven zero-area CSV rows are excluded "
        "from converted labels and recorded in merge_report.json.\n\n"
        "New labels are supplied annotations, pending human correction and review. "
        "draft_labels contains the converted proposals. Save corrected annotations under "
        "reviewed_labels/GROUP, then update the matching labels/train files and record "
        "actual reviewed/reviewed_by evidence in manifesto.json. "
        "Resolve the Apache-2.0 versus CC-BY-SA-4.0 source discrepancy before training. "
        "training_ready is false; training has not been restarted.\n\n"
        "See sources.jsonl, merge_report.json, and sources/inspection_annotated_samples.jpg.\n")
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--inspection",type=Path)
    args=p.parse_args()
    report=mesclar(args.base,args.archive,args.output,args.inspection)
    print(json.dumps({k:v for k,v in report.items() if not k.startswith("excluded_")},indent=2))


if __name__=="__main__":
    main()

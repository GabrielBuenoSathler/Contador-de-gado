#!/usr/bin/env python3
"""Gera propostas de vacas inteiras em uma nova versão Cows2021."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil

from importar_cows2021 import contact_sheet, data_yaml, link_copy, sha256, summary, write_json
from preparar_revisao import rotular, suprimir_duplicadas


def correspondencias(torsos, boxes, minimum=0.5):
    """Associa cada torso conhecido a uma proposta distinta pela área coberta."""
    candidates = []
    for i, (x1, y1, x2, y2) in enumerate(torsos):
        area = (x2-x1)*(y2-y1)
        for j, box in enumerate(boxes):
            a, b, c, d = box["xyxy"]
            coverage = max(0,min(x2,c)-max(x1,a))*max(0,min(y2,d)-max(y1,b))/area
            if coverage >= minimum:
                candidates.append((coverage, box["confidence"], i, j))
    matched, used = set(), set()
    for coverage, confidence, i, j in sorted(candidates, reverse=True):
        if i not in matched and j not in used:
            matched.add(i)
            used.add(j)
    return sorted(set(range(len(torsos))) - matched)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--finalize-only", action="store_true", help="Refinaliza as propostas existentes sem repetir inferência")
    args = p.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    old = json.loads((source / "manifesto.json").read_text())
    if args.finalize_only:
        review = json.loads((output / "review_manifesto.json").read_text())
        if review.get("status") != "whole_cow_proposals_pending_review" or review.get("reviewed_images") != 0:
            raise ValueError("Refinalização aceita apenas a versão automática ainda não revisada")
        records = review["records"]
        previous = json.loads((output / "manifesto.json").read_text())
        for record in previous["records"]:
            image = output / record["image"]
            if not image.resolve().is_relative_to(output) or Path(record["image"]).parts[0] != "images":
                raise ValueError("Caminho de imagem inesperado")
        for record in previous["records"]:
            (output / record["image"]).unlink()
            (output / "labels" / record["split"] / (record["stem"] + ".txt")).unlink()
    else:
        output.mkdir(parents=True, exist_ok=False)
        records = []
        for original in old["records"]:
            record = dict(original)
            relative = Path("review_images") / record["split"] / Path(record["image"]).name
            link_copy(source / record["image"], output / relative)
            torso_label = Path("reference_torso_labels") / record["split"] / (record["stem"] + ".txt")
            (output / torso_label).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / "labels" / record["split"] / (record["stem"] + ".txt"), output / torso_label)
            record.update(image=str(relative), source_dataset_name=source.name,
                original_image=original["image"], source_torso_label=str(torso_label),
                source_torso_count=original["boxes"], annotation_scope="whole_visible_cow_proposal",
                annotation_origin="pretrained_cow_detector_four_rotations", reviewed=False, reviewed_by=None)
            records.append(record)
        draft = dict(status="whole_cow_draft_in_progress", training_ready=False, records=records)
        write_json(output / "manifesto.json", draft)
        rotular(output, args.model, imgsz=args.imgsz, conf=args.conf, rotacoes=True, log_every=100)
    raw = output / "raw_predictions_iou_only.json"
    if not raw.exists():
        shutil.copy2(output / "predictions.json", raw)
    predictions = json.loads(raw.read_text())
    changed = set()
    removed_duplicates = 0
    for row in predictions["predictions"]:
        filtered = suprimir_duplicadas(row["boxes"], .85, "ios")
        if len(filtered) != len(row["boxes"]):
            changed.add(row["image"])
            removed_duplicates += len(row["boxes"]) - len(filtered)
        row["boxes"] = filtered
    predictions["contained_box_suppression_ios"] = .85
    write_json(output / "predictions.json", predictions)
    index = {r["image"]: r["boxes"] for r in predictions["predictions"]}
    for record in records:
        label = output / "draft_labels" / record["group"] / (record["stem"] + ".txt")
        label.write_text("".join("0 " + " ".join(f"{v:.10f}" for v in b["xywhn"]) + "\n"
                                 for b in index[record["image"]]))
    if changed:
        import cv2
        cv2.setNumThreads(1)
        def refresh_preview(record):
            frame = cv2.imread(str(output / record["image"]))
            for b in index[record["image"]]:
                x1,y1,x2,y2 = map(round,b["xyxy"])
                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
                cv2.putText(frame,f'cow {b["confidence"]:.2f}',(x1,max(16,y1-4)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,255),1,cv2.LINE_AA)
            h,w = frame.shape[:2]
            cv2.imwrite(str(output / "previews" / record["group"] / Path(record["image"]).name),
                        cv2.resize(frame,(960,round(h*960/w))))
        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(refresh_preview,(r for r in records if r["image"] in changed)))
    active, unresolved = [], []
    for record in records:
        boxes = index[record["image"]]
        torsos = []
        for line in (output / record["source_torso_label"]).read_text().splitlines():
            if not line.strip():
                continue
            _, x, y, w, h = map(float, line.split())
            torsos.append(((x-w/2)*record["width"], (y-h/2)*record["height"],
                           (x+w/2)*record["width"], (y+h/2)*record["height"]))
        missing = correspondencias(torsos, boxes)
        record.update(boxes=len(boxes), unmatched_source_torsos=missing, is_confirmed_negative=False,
            draft_label=str(Path("draft_labels") / record["group"] / (record["stem"] + ".txt")),
            review_priority="high" if missing or not boxes else "normal")
        record["included_in_yolo_draft"] = bool(boxes) and not missing
        if not record["included_in_yolo_draft"]:
            unresolved.append(dict(image=record["image"], reason="known_cows_not_covered" if missing else "no_predictions",
                                   source_torsos=len(torsos), predictions=len(boxes), unmatched_source_torsos=missing))
            continue
        relative = Path("images") / record["split"] / Path(record["image"]).name
        link_copy(output / record["image"], output / relative)
        label = output / "labels" / record["split"] / (record["stem"] + ".txt")
        label.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output / record["draft_label"], label)
        active.append({**record, "review_image": record["image"], "image": str(relative)})
    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            (output / kind / split).mkdir(parents=True, exist_ok=True)
    metadata = dict(status="whole_cow_proposals_pending_review", training_ready=False,
        training_blockers=["human_annotation_review_required"], annotation_scope="whole_visible_cow_proposal",
        target_class={0: "cow"}, source_dataset_name=source.name, source_manifest_sha256=sha256(source / "manifesto.json"),
        model=str(args.model), model_sha256=sha256(args.model), imgsz=args.imgsz, confidence=args.conf,
        rotations=[0,90,180,270], merge_nms_iou=0.5, contained_box_suppression_ios=.85, source_images=len(records),
        split_policy=old["split_policy"], evaluation_limitation=old["evaluation_limitation"],
        license=old["license"], license_url=old["license_url"], use_restriction=old["use_restriction"],
        reviewed_images=0, unresolved_images=unresolved,
        source_coverage_note="Known torsos must match distinct cow proposals covering >=50% of torso area. "
            "This is a missing-cow flag, not evidence of complete or accurate human annotation.",
        annotation_policy="Propose boxes around all visible cow parts, including heads; crop at image boundaries. "
            "Original torso boxes are reference-only and are never relabeled as whole cows without changing geometry.")
    write_json(output / "review_manifesto.json", {**metadata, "records": records})
    write_json(output / "manifesto.json", {**metadata, "summary": summary(active), "records": active})
    data_yaml(output)
    shutil.copy2(source / "sources.jsonl", output / "sources.jsonl")
    contact_sheet(output, active)
    report = dict(source_images=len(records), proposed_boxes=sum(r["boxes"] for r in records),
        removed_contained_duplicates=removed_duplicates,
        included_images=len(active), excluded_pending_correction=len(unresolved),
        summary=summary(active), excluded_by_source_split=dict(Counter(Path(r["image"]).parts[1] for r in unresolved)))
    write_json(output / "relabel_report.json", report)
    (output / "README.md").write_text(
        "# Cows2021 — whole-cow proposals, class 0 = cow\n\n"
        "Four rotated views of a pretrained cow detector produce new whole-animal box proposals. "
        "All original images have drafts and previews in review_images/, draft_labels/, and previews/. "
        "Original torso annotations remain in reference_torso_labels/ for comparison.\n\n"
        "images/ and labels/ contain only the draft subset where distinct cow proposals cover all known "
        "source torsos. Images with missing known cows are retained for correction and excluded from YOLO "
        "export; missed detections are never treated as confirmed negative training examples.\n\n"
        "All proposals still require human correction and review. No human-reviewed labels are claimed, "
        "and training_ready is false. The source non-commercial license and evaluation limitations still apply.\n")
    print("RELABEL COMPLETE", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

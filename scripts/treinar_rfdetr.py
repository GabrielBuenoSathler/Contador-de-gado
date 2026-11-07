#!/usr/bin/env python3
"""Treina RF-DETR no dataset YOLO existente, preservando os splits e o teste."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gado_identifier.caminhos import RAIZ_PROJETO, EXTENSOES_IMAGEM


def auditar_dataset(data):
    """Valida o layout preparado pelo projeto e registra hashes das anotações."""
    data = data.resolve()
    config = yaml.safe_load(data.read_text(encoding="utf-8"))
    if config.get("names") not in ({0: "cow"}, ["cow"]):
        raise ValueError("O dataset deve declarar apenas a classe 0 = cow.")
    root = Path(config.get("path", "."))
    if not root.is_absolute():
        root = data.parent / root
    root = root.resolve()
    manifesto = root / "manifesto.json"
    if not manifesto.is_file():
        raise ValueError("Dataset sem manifesto.json de origem/divisão.")
    provenance = json.loads(manifesto.read_text(encoding="utf-8"))
    records = provenance.get("records", [])
    if not records:
        raise ValueError("Manifesto sem registros de origem.")
    groups, index = {}, {}
    for record in records:
        group, split = record["group"], record["split"]
        if groups.setdefault(group, split) != split:
            raise ValueError(f"Grupo presente em mais de um split: {group}")
        # Pacotes com revisão explícita precisam estar aprovados por uma pessoa.
        if "reviewed" in record and not (record["reviewed"] and record.get("reviewed_by")):
            raise ValueError(f"Anotação ainda não revisada: {record}")
        key = (split, record["stem"])
        if key in index:
            raise ValueError(f"Registro duplicado no manifesto: {key}")
        index[key] = record
    seen, image_hashes, summary = set(), {}, {}
    for split in ("train", "val", "test"):
        # Este comando aceita o layout produzido por preparar_dataset.py.
        if config.get(split) != f"images/{split}":
            raise ValueError(f"Layout esperado: {split}: images/{split}")
        images = sorted(p for p in (root / "images" / split).rglob("*")
                        if p.suffix.lower() in EXTENSOES_IMAGEM)
        if not images:
            raise ValueError(f"Split vazio: {split}")
        digest, boxes, negatives = hashlib.sha256(), 0, 0
        for image in images:
            relative = image.relative_to(root / "images" / split)
            label = root / "labels" / split / relative.with_suffix(".txt")
            content = label.read_bytes()  # Ausência de label não é negativo.
            key = (split, image.stem)
            if key not in index or key in seen:
                raise ValueError(f"Imagem divergente do manifesto: {image}")
            seen.add(key)
            image_hash = hashlib.sha256(image.read_bytes()).hexdigest()
            previous = image_hashes.setdefault(image_hash, split)
            if previous != split:
                raise ValueError(f"Imagem idêntica em splits distintos: {image}")
            lines = content.decode("utf-8").strip().splitlines()
            for line in lines:
                fields = line.split()
                if len(fields) != 5 or fields[0] != "0":
                    raise ValueError(f"Formato/classe inválido: {label}: {line}")
                x, y, w, h = map(float, fields[1:])
                if not (all(math.isfinite(v) for v in (x, y, w, h))
                        and 0 <= x <= 1 and 0 <= y <= 1
                        and 0 < w <= 1 and 0 < h <= 1):
                    raise ValueError(f"Caixa inválida: {label}: {line}")
            if len(lines) != index[key]["boxes"]:
                raise ValueError(f"Número de caixas diverge do manifesto: {label}")
            boxes += len(lines)
            negatives += not lines
            digest.update(str(relative).encode() + b"\0" + content + b"\0" + image_hash.encode())
        summary[split] = dict(images=len(images), boxes=boxes, negatives=negatives,
                              sha256=digest.hexdigest())
    if seen != set(index):
        raise ValueError("Manifesto contém imagens ausentes do dataset.")
    return {"data": str(data), "source": provenance.get("source"), "groups": groups,
            "manifest_sha256": hashlib.sha256(manifesto.read_bytes()).hexdigest(),
            "splits": summary}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--modelo", choices=("nano", "small", "medium"), default="small")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch, args.grad_accum, args.resolution) < 1 or args.workers < 0:
        parser.error("Épocas, batch, acumulação e resolução devem ser positivos; workers >= 0.")
    if args.resolution % 32:
        parser.error("A resolução de Nano/Small/Medium deve ser múltipla de 32.")
    try:
        audit = auditar_dataset(args.data)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        parser.error(f"Falha na auditoria: {exc}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = (args.output or RAIZ_PROJETO / "saidas" / "treinos" / f"rfdetr_{args.modelo}_{stamp}").resolve()
    if output.exists():
        parser.error("A pasta de saída já existe; escolha outra para preservar os resultados.")
    options = dict(dataset_dir=str(args.data.resolve().parent), output_dir=str(output),
                   epochs=args.epochs, batch_size=args.batch, grad_accum_steps=args.grad_accum,
                   num_workers=args.workers, lr=1e-4, seed=42, resolution=args.resolution,
                   multi_scale=False, expanded_scales=False, run_test=False,
                   tensorboard=False, wandb=False, early_stopping=True,
                   early_stopping_patience=10)
    description = dict(model=args.modelo, device=args.device, rfdetr="1.11.2",
                       options=options, audit=audit)
    print(json.dumps(description, indent=2), flush=True)
    if args.dry_run:
        return 0
    try:
        import torch
        import rfdetr
        from importlib.metadata import version
    except ImportError as exc:
        parser.error(f"Dependência ausente: {exc}. Instale requirements-rfdetr.txt em ambiente separado.")
    if version("rfdetr") != "1.11.2":
        parser.error("Use rfdetr==1.11.2 (requirements-rfdetr.txt).")
    if args.device == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA indisponível.")
        # Executa cálculo real, inclusive quando nvidia-smi falha por NVML.
        (torch.ones(8, device="cuda") @ torch.ones(8, device="cuda")).item()
    torch.set_num_threads(4)
    description["runtime"] = dict(torch=torch.__version__, cuda=torch.version.cuda,
                                  hardware=torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu")
    output.mkdir(parents=True, exist_ok=False)
    (output / "experimento.json").write_text(json.dumps(description, indent=2), encoding="utf-8")
    model_cls = getattr(rfdetr, {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium"}[args.modelo])
    model = model_cls(device=args.device, resolution=args.resolution)
    model.train(**options)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

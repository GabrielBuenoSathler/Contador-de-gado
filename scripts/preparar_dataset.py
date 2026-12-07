#!/usr/bin/env python3
"""Prepara o ZIP Cattle_drone_images como YOLO, sem misturar fazenda/data."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path, PurePosixPath
import random
from zipfile import ZipFile

from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("--destino", type=Path, default=Path("dados/dataset/cattle_yolo"))
    parser.add_argument("--lado", type=int, default=960)
    args = parser.parse_args()
    if args.lado <= 0:
        parser.error("--lado deve ser maior que zero.")
    root = args.destino.resolve()
    if (root / "manifesto.json").exists():
        parser.error("O destino já contém um dataset preparado; escolha outro destino.")
    with ZipFile(args.zip) as archive:
        images = sorted(n for n in archive.namelist() if n.lower().endswith(".jpg"))
        labels = {}
        for name in archive.namelist():
            stem = PurePosixPath(name).stem
            if name.endswith(".txt") and stem.startswith("DJI_"):
                if stem in labels:
                    raise ValueError(f"Anotação duplicada: {stem}")
                content = archive.read(name).decode().strip()
                for line in content.splitlines():
                    values = line.split()
                    if len(values) != 5 or values[0] != "0":
                        raise ValueError(f"Classe/formato inesperado: {name}: {line}")
                    x, y, w, h = map(float, values[1:])
                    if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                        raise ValueError(f"Caixa inválida: {name}: {line}")
                labels[stem] = content
        records = []
        for name in images:
            path = PurePosixPath(name)
            if len(path.parts) < 4 or len(path.parts[3]) < 12:
                raise ValueError(f"Caminho não contém grupo/data esperados: {name}")
            if path.stem not in labels:
                raise ValueError(f"Imagem sem anotação: {name}")
            records.append({"source": name, "stem": path.stem,
                            "group": path.parts[1] + "/" + path.parts[3][4:12],
                            "boxes": len(labels[path.stem].splitlines())})
        if len({r["stem"] for r in records}) != len(records):
            raise ValueError("Nomes de imagens duplicados")
        groups = sorted({r["group"] for r in records})
        if len(groups) < 5:
            raise ValueError(
                f"São necessários pelo menos 5 grupos independentes para separar "
                f"treino, validação e teste sem misturar grupos. Encontrados: {len(groups)}."
            )
        rng = random.Random(42)
        totals = [len(records), sum(r["boxes"] > 0 for r in records), sum(r["boxes"] for r in records)]
        if totals[1] == 0 or totals[2] == 0:
            raise ValueError("O conjunto não contém caixas positivas para treinar e avaliar.")
        # Busca reproduzível por partições de grupos com imagens/positivos/caixas equilibrados.
        best = None
        for _ in range(10000):
            shuffled = rng.sample(groups, len(groups))
            mapping = {g: ("val" if i < 2 else "test" if i < 4 else "train")
                       for i, g in enumerate(shuffled)}
            counts = {s: [0, 0, 0] for s in ("train", "val", "test")}
            for r in records:
                c = counts[mapping[r["group"]]]
                c[0] += 1
                c[1] += r["boxes"] > 0
                c[2] += r["boxes"]
            score = sum((counts[s][j] / totals[j] - ratio) ** 2
                        for s, ratio in (("train", .7), ("val", .15), ("test", .15))
                        for j in range(3))
            if best is None or score < best[0]:
                best = score, mapping
        mapping = best[1]
        for split in ("train", "val", "test"):
            for kind in ("images", "labels"):
                (root / kind / split).mkdir(parents=True, exist_ok=True)

        def convert(record):
            split = mapping[record["group"]]
            record["split"] = split
            with Image.open(io.BytesIO(archive.read(record["source"]))) as original:
                # Coordenadas das anotações se referem aos pixels armazenados.
                image = original.convert("RGB")
                image.thumbnail((args.lado, args.lado), Image.Resampling.LANCZOS)
                image.save(root / "images" / split / (record["stem"] + ".jpg"), quality=92)
            (root / "labels" / split / (record["stem"] + ".txt")).write_text(
                labels[record["stem"]] + "\n", encoding="utf-8")

        with ThreadPoolExecutor(max_workers=4) as pool:
            for i, _ in enumerate(pool.map(convert, records), 1):
                if i % 100 == 0:
                    print(f"Preparadas {i}/{len(records)} imagens", flush=True)
    summary = {s: {"images": sum(r["split"] == s for r in records),
                   "positive_images": sum(r["split"] == s and r["boxes"] > 0 for r in records),
                   "boxes": sum(r["boxes"] for r in records if r["split"] == s)}
               for s in ("train", "val", "test")}
    (root / "data.yaml").write_text(
        f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: cow\n")
    (root / "manifesto.json").write_text(json.dumps(
        {"source": str(args.zip.resolve()), "seed": 42, "max_side": args.lado,
         "groups": mapping, "summary": summary,
         "labels_without_images": sorted(set(labels) - {r["stem"] for r in records}),
         "records": records}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Baixa arquivos de datasets, filtra gado e cria splits YOLO reproduzíveis.

Exemplo:
  python scripts/baixar_datasets.py \
    --source waid=https://github.com/xiaohuicui/WAID/archive/refs/heads/main.zip \
    --destino dados/dataset/cattle_full

Cada fonte deve conter imagens e rótulos YOLO (arquivos .txt) e um data.yaml
com os nomes das classes. O script nunca usa o conjunto de teste da fonte como
treino: ele reorganiza por grupo de origem, preservando o grupo no mesmo split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
import urllib.request
from urllib.parse import urlparse
import zipfile
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = {"cattle", "cow", "cows", "bovine", "gado", "boi", "bois"}
# O pacote oficial do WAID não inclui data.yaml em algumas versões do arquivo.
# A ordem publicada pelo dataset é: sheep, cattle, seal, camelus, zebra, kiang.
KNOWN_CLASSES = {
    "waid": ["sheep", "cattle", "seal", "camelus", "zebra", "kiang"],
}


def progresso(prefixo: str, atual: int, total: int) -> None:
    if not total:
        print(f"\r{prefixo}: {atual / 1024**2:,.1f} MiB", end="", flush=True)
        return
    largura = 30
    proporcao = atual / total if total else 0
    preenchido = int(largura * min(proporcao, 1))
    barra = "#" * preenchido + "-" * (largura - preenchido)
    texto = f"\r{prefixo} [{barra}] {proporcao * 100:6.2f}%"
    print(texto, end="", flush=True)
    if total and atual >= total:
        print()


def baixar(url: str, destino: Path) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            f"URL inválida: {url!r}. Informe um endereço completo começando com http:// ou https://"
        )
    print(f"Baixando {url}", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "gado-identifier/0.1"})
    with urllib.request.urlopen(request) as response, destino.open("wb") as out:
        total = int(response.headers.get("Content-Length", "0"))
        atual = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            atual += len(chunk)
            progresso("download", atual, total)
    if not total:
        print(f"download concluído ({atual / 1024**2:.1f} MiB)", flush=True)


def extrair(arquivo: Path, destino: Path) -> None:
    if zipfile.is_zipfile(arquivo):
        with zipfile.ZipFile(arquivo) as archive:
            archive.extractall(destino)
        return
    if tarfile.is_tarfile(arquivo):
        with tarfile.open(arquivo) as archive:
            archive.extractall(destino, filter="data")
        return
    raise ValueError(f"Formato não suportado: {arquivo}")


def nomes_yaml(root: Path) -> list[str]:
    """Lê names de YAML simples sem exigir PyYAML."""
    for yaml in list(root.rglob("data.yaml")) + list(root.rglob("*.yaml")):
        text = yaml.read_text(encoding="utf-8", errors="ignore")
        for line in text.splitlines():
            if "names:" not in line:
                continue
            value = line.split("names:", 1)[1].strip()
            if value.startswith("[") and value.endswith("]"):
                return [x.strip(" '\"") for x in value[1:-1].split(",") if x.strip()]
        mapping = []
        active = False
        for line in text.splitlines():
            if line.strip() == "names:":
                active = True
                continue
            if active and line.startswith(" ") and ":" in line:
                mapping.append(line.split(":", 1)[1].strip(" '\""))
            elif active and line and not line.startswith(" "):
                break
        if mapping:
            return mapping
    return []


def classe_gado(names: list[str]) -> set[int]:
    ids = {i for i, name in enumerate(names) if name.lower().strip() in CLASS_NAMES}
    if not ids:
        raise ValueError(f"Não encontrei classe de gado em names={names!r}")
    return ids


def grupo(path: Path, source: str) -> str:
    parts = path.parts
    # Voos e pastas de origem são melhores grupos do que o nome do arquivo.
    parent = path.parent.name or "root"
    return f"{source}:{parent}"


def split_for(group_name: str) -> str:
    value = int(hashlib.sha256(group_name.encode()).hexdigest()[:8], 16) % 100
    return "train" if value < 70 else "val" if value < 85 else "test"


def processar(source: str, root: Path, output: Path, keep_negatives: bool) -> dict:
    names = nomes_yaml(root) or KNOWN_CLASSES.get(source.lower(), [])
    cattle_ids = classe_gado(names)
    images = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise ValueError(f"Nenhuma imagem encontrada em {root}")
    labels = {p.stem: p for p in root.rglob("*.txt")}
    counts = {s: 0 for s in ("train", "val", "test")}
    boxes = {s: 0 for s in counts}
    for indice, image in enumerate(images, 1):
        progresso(f"{source} imagens", indice, len(images))
        label = labels.get(image.stem)
        selected: list[str] = []
        if label and label.exists():
            for line in label.read_text(encoding="utf-8", errors="ignore").splitlines():
                fields = line.split()
                if len(fields) != 5:
                    continue
                try:
                    class_id = int(fields[0])
                    values = [float(x) for x in fields[1:]]
                except ValueError:
                    continue
                if class_id in cattle_ids and all(0 <= x <= 1 for x in values):
                    selected.append("0 " + " ".join(f"{x:.6f}" for x in values))
        if not selected and not keep_negatives:
            continue
        group_name = grupo(image, source)
        split = split_for(group_name)
        stem = f"{source}_{hashlib.sha1(str(image.relative_to(root)).encode()).hexdigest()[:12]}"
        image_out = output / "images" / split / f"{stem}{image.suffix.lower()}"
        label_out = output / "labels" / split / f"{stem}.txt"
        image_out.parent.mkdir(parents=True, exist_ok=True)
        label_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image, image_out)
        label_out.write_text("\n".join(selected) + ("\n" if selected else ""), encoding="utf-8")
        counts[split] += 1
        boxes[split] += len(selected)
    return {"source": source, "images": counts, "boxes": boxes, "class_names": names}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", required=True, metavar="NOME=URL")
    parser.add_argument("--destino", type=Path, required=True)
    parser.add_argument("--keep-negatives", action="store_true", help="mantém imagens sem gado anotado")
    args = parser.parse_args(argv)
    args.destino.mkdir(parents=True, exist_ok=False)
    reports = []
    with tempfile.TemporaryDirectory(prefix="gado-download-") as temp:
        for spec in args.source:
            if "=" not in spec:
                raise ValueError(f"--source precisa de NOME=URL: {spec}")
            name, url = spec.split("=", 1)
            archive = Path(temp) / f"{name}.archive"
            extracted = Path(temp) / name
            baixar(url, archive)
            extracted.mkdir()
            extrair(archive, extracted)
            reports.append(processar(name, extracted, args.destino, args.keep_negatives))
    (args.destino / "data.yaml").write_text(
        f"path: {args.destino.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames: [cow]\n",
        encoding="utf-8")
    (args.destino / "download_manifest.json").write_text(
        json.dumps({"sources": reports, "keep_negatives": args.keep_negatives}, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps(reports, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Aguarda um treino YOLO terminar e avalia seu best.pt no split test."""

from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
import time
from pathlib import Path


def processo_ativo(pid: int) -> bool:
    stat = Path(f"/proc/{pid}/stat")
    try:
        # Um processo zumbi terminou, embora ainda apareça na tabela de processos.
        return stat.read_text().rsplit(") ", 1)[1][0] != "Z"
    except FileNotFoundError:
        return False
    except (IndexError, OSError):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True


def ultima_epoca(csv_path: Path) -> int:
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = csv.DictReader(handle)
        last = None
        for row in rows:
            last = row
    return int(last["epoch"]) if last else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True, help="PID do processo de treino")
    parser.add_argument("--run-dir", type=Path, required=True, help="Pasta do treino Ultralytics")
    parser.add_argument("--data", type=Path, required=True, help="data.yaml do mesmo dataset")
    parser.add_argument("--epochs", type=int, required=True, help="Número de épocas planejado")
    parser.add_argument("--train-log", type=Path, help="Log para reconhecer parada antecipada normal")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--avaliador", type=Path, default=Path(__file__).with_name("avaliar_modelo.py"))
    parser.add_argument("--intervalo", type=int, default=30, help="Segundos entre verificações")
    parser.add_argument("--imgsz", type=int, default=768)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if args.pid <= 0 or args.epochs <= 0 or args.intervalo <= 0:
        parser.error("pid, epochs e intervalo precisam ser positivos")
    for path in (args.data, args.avaliador):
        if not path.is_file():
            parser.error(f"Arquivo não encontrado: {path}")

    report = args.run_dir / "metricas_teste_final.json"
    if report.exists():
        print(f"Teste já registrado: {report}", flush=True)
        return 0
    print(f"Aguardando fim do treino PID {args.pid}...", flush=True)
    while processo_ativo(args.pid):
        time.sleep(args.intervalo)

    results = args.run_dir / "results.csv"
    if not results.is_file():
        print(f"Treino terminou sem results.csv: {results}", file=sys.stderr)
        return 1
    epoch = ultima_epoca(results)
    log = args.train_log.read_text(errors="replace") if args.train_log and args.train_log.is_file() else ""
    early_stop = bool(re.search(r"EarlyStopping:.*[Tt]raining stopped early", log))
    if epoch < args.epochs and not early_stop:
        print(f"Treino interrompido na época {epoch}/{args.epochs}; teste não executado.", file=sys.stderr)
        return 1
    best = args.run_dir / "weights" / "best.pt"
    if not best.is_file():
        print(f"Checkpoint não encontrado: {best}", file=sys.stderr)
        return 1

    print(f"Treino concluído na época {epoch}; avaliando {best} no test...", flush=True)
    command = [str(args.python), str(args.avaliador), str(args.data),
               "--modelo", str(best), "--split", "test",
               "--imgsz", str(args.imgsz), "--batch", str(args.batch),
               "--device", args.device, "--project", str(args.run_dir / "avaliacoes"),
               "--output", str(report)]
    result = subprocess.run(command, check=False)
    if result.returncode == 0:
        print(f"Métricas salvas em {report}", flush=True)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())

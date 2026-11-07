#!/usr/bin/env python3
"""Compara criação de IDs e velocidade no mesmo trecho, sem presumir contagem real."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--modelo", required=True, type=Path)
    parser.add_argument("--inicio", type=float, default=120)
    parser.add_argument("--quadros", type=int, default=1000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reid-model", type=Path,
                        help="Se informado, compara ReID OFF/ON em 768, com todos os demais parâmetros iguais.")
    args = parser.parse_args()
    if args.quadros < 1 or args.inicio < 0:
        parser.error("Quadros deve ser positivo e início não negativo.")
    if args.reid_model and not args.reid_model.is_file():
        parser.error("Modelo ReID não encontrado.")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(video=str(args.video.resolve()), modelo=str(args.modelo.resolve()),
                  inicio_s=args.inicio, quadros_solicitados=args.quadros,
                  ground_truth=None,
                  aviso="Menos IDs não demonstra maior precisão; requer revisão visual de identidade.",
                  resultados={})
    cases = [("anterior_512", 512, 5, 1, .5),
             ("ajustado_512", 512, 15, .6, .6),
             ("ajustado_768", 768, 15, .6, .6)]
    if args.reid_model:
        cases = [("sem_reid_768", 768, 15, .6, .6),
                 ("com_reid_768", 768, 15, .6, .6)]
        report["reid_model"] = str(args.reid_model.resolve())
    for name, size, observations, nms, new_conf in cases:
        summary = args.output.resolve() / f"{name}.json"
        command = [sys.executable, "-u", str(Path(__file__).with_name("video_rfdetr_servidor.py")),
                   str(args.video.resolve()), "--modelo", str(args.modelo.resolve()),
                   "--inicio", str(args.inicio), "--max-frames", str(args.quadros),
                   "--imgsz", str(size), "--min-frames", str(observations),
                   "--nms-iou", str(nms), "--new-track-thresh", str(new_conf),
                   "--sem-video", "--resumo", str(summary)]
        if args.reid_model:
            if name.startswith("com_reid"):
                command.extend(["--reid-model", str(args.reid_model.resolve()),
                                "--appearance-thresh", "0.85", "--proximity-thresh", "0.3"])
            else:
                command.append("--no-reid")
        print(f"Executando {name}", flush=True)
        with (args.output / f"{name}.log").open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = json.loads(summary.read_text())
        if result["quadros"] != args.quadros:
            raise ValueError("Trecho não contém todos os quadros solicitados; escolha um trecho menor.")
        report["resultados"][name] = {k: result[k] for k in
            ("imgsz", "min_frames", "nms_iou", "quadros", "unicos_estimados", "pico",
             "inferencia_ms_medio", "processamento_fps")}
        report["resultados"][name]["ids_criados"] = result["diagnostico"]["ids_criados"]
        report["resultados"][name]["ids_descartados"] = result["diagnostico"]["ids_descartados"]
        report["resultados"][name]["reid"] = result["diagnostico"]["reid"]
        report["resultados"][name]["tracker_options"] = result["tracker_options"]
        (args.output / "comparacao.json").write_text(json.dumps(report, indent=2))
        print(json.dumps({name: report["resultados"][name]}, indent=2), flush=True)


if __name__ == "__main__":
    main()

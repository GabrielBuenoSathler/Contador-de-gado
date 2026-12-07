#!/usr/bin/env python3
"""Transmite vídeo com YOLO + SAHI e BoT-SORT após unir os recortes."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import struct
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def pares_caixas_sobrepostas(cows, limiar_iou=0.5, limiar_ios=0.8):
    """Retorna pares com sobreposição alta para revisão, sem descartá-los."""
    pares = []
    for i, a in enumerate(cows):
        ax1, ay1, ax2, ay2 = map(float, a.xyxy)
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        if area_a <= 0:
            continue
        for j in range(i + 1, len(cows)):
            b = cows[j]
            bx1, by1, bx2, by2 = map(float, b.xyxy)
            area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            if area_b <= 0:
                continue
            intersection = (max(0.0, min(ax2, bx2) - max(ax1, bx1))
                            * max(0.0, min(ay2, by2) - max(ay1, by1)))
            if intersection <= 0:
                continue
            union = area_a + area_b - intersection
            iou = intersection / union if union else 0.0
            ios = intersection / min(area_a, area_b)
            if iou >= limiar_iou or ios >= limiar_ios:
                pares.append(dict(indice_a=i, indice_b=j, id_a=a.id, id_b=b.id,
                                  iou=round(iou, 4), ios=round(ios, 4)))
    return pares


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("--modelo", required=True)
    parser.add_argument("--tracker", type=Path, required=True)
    parser.add_argument("--conf", type=float, default=0.65)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--slice-size", type=int, default=512)
    parser.add_argument("--overlap", type=float, default=0.2)
    parser.add_argument("--match-threshold", type=float, default=0.5)
    parser.add_argument("--overlap-iou", type=float, default=0.5,
                        help="IoU mínimo para registrar um par de caixas suspeito.")
    parser.add_argument("--overlap-ios", type=float, default=0.8,
                        help="IoS mínimo para registrar um par de caixas suspeito.")
    parser.add_argument("--min-frames", type=int, default=15)
    parser.add_argument("--largura", type=int, default=1280)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--inicio", type=float, default=0, help="Segundo inicial do vídeo.")
    parser.add_argument("--sem-video", action="store_true")
    parser.add_argument("--resumo", type=Path,
                        help="Caminho do resumo JSON; o histórico fica em *.quadros.jsonl ao lado.")
    args = parser.parse_args()
    if (not 0 < args.conf <= 1 or args.imgsz <= 0 or args.imgsz % 32
            or args.slice_size <= 0 or not 0 <= args.overlap < 1
            or not 0 < args.match_threshold <= 1 or args.min_frames < 1
            or not 0 <= args.overlap_iou <= 1 or not 0 <= args.overlap_ios <= 1
            or args.largura < 1 or args.max_frames < 0
            or not math.isfinite(args.inicio) or args.inicio < 0):
        parser.error("Confira os tamanhos, limiares e número de quadros.")
    canal = sys.stdout.buffer
    sys.stdout = sys.stderr
    deps = Path(__file__).resolve().parent / "deps"
    if deps.is_dir():
        sys.path.insert(0, str(deps))

    import cv2
    import numpy as np
    import torch
    import yaml
    from ultralytics.engine.results import Boxes, Results
    from ultralytics.trackers.bot_sort import BOTSORT
    from gado_identifier.contador import ContagemVideo
    from gado_identifier.deteccao_sahi import DetectorSAHI
    from gado_identifier.rastreamento_rfdetr import associar_ids

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponível.")
    (torch.ones(8, device="cuda") @ torch.ones(8, device="cuda")).item()
    torch.set_num_threads(4)
    options = yaml.safe_load(args.tracker.read_text())
    if options.get("tracker_type") != "botsort" or options.get("with_reid"):
        raise ValueError("Use o preset botsort_sahi.yaml, com ReID desativado.")
    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        raise ValueError(f"Vídeo não pôde ser aberto: {args.video}")
    if args.inicio:
        capture.set(cv2.CAP_PROP_POS_MSEC, args.inicio * 1000)
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not 0 < fps < 240:
        fps = 30
    options["track_buffer"] = max(1, round(options["track_buffer"] * fps / 30))
    tracker = BOTSORT(SimpleNamespace(**options))
    detector = DetectorSAHI(args.modelo, conf=min(args.conf, options["track_low_thresh"]),
        imgsz=args.imgsz, slice_size=args.slice_size, overlap=args.overlap,
        match_threshold=args.match_threshold)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report = args.resumo or Path(__file__).resolve().parent / "saidas" / f"sahi_{stamp}.json"
    caminho_registros = report.with_suffix(".quadros.jsonl")
    counter = ContagemVideo()
    quadros = 0
    total_deteccao_ms = 0.0
    complete = False
    deadline = time.monotonic()
    print(f"YOLO + SAHI: modelo={args.modelo}; conf={args.conf}; recorte={args.slice_size}; "
          f"overlap={args.overlap}; GPU={torch.cuda.get_device_name(0)}", flush=True)

    def salvar():
        report.write_text(json.dumps(dict(modelo=args.modelo, video=args.video,
            conf=args.conf, imgsz=args.imgsz, sahi=detector.options,
            inicio_s=args.inicio, max_frames=args.max_frames, fps_fonte=fps,
            tracker=options, min_frames=args.min_frames, completo=complete,
            overlap_thresholds=dict(iou=args.overlap_iou, ios=args.overlap_ios),
            quadros=quadros, pico=counter.pico,
            ids_confirmados=counter.distintos(args.min_frames),
            deteccao_ms_medio=total_deteccao_ms / quadros if quadros else None,
            nota="Detecção cronometrada após aquecimento, com CUDA sincronizado; inclui recortes e fusão. "
                 "IDs confirmados são estimativas, não contagem real de animais únicos.",
            registros_jsonl=caminho_registros.name), indent=2), encoding="utf-8")

    registros = None
    try:
        report.parent.mkdir(parents=True, exist_ok=True)
        registros = caminho_registros.open("w", encoding="utf-8")
        while True:
            ok, frame = capture.read()
            if not ok:
                complete = True
                break
            if quadros == 0:
                detector.detectar(frame)  # Aquecimento excluído da medição.
                torch.cuda.synchronize()
                deadline = time.monotonic()
            torch.cuda.synchronize()
            start = time.perf_counter()
            data = detector.detectar(frame)
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - start) * 1000
            tracks = tracker.update(Boxes(data, frame.shape[:2]), img=frame)
            cows = associar_ids(list(zip(data[:, :4], data[:, 4])), tracks, args.conf)
            sobreposicoes = pares_caixas_sobrepostas(
                cows, limiar_iou=args.overlap_iou, limiar_ios=args.overlap_ios)
            registros.write(json.dumps(dict(quadro=quadros + 1, agora=len(cows),
                deteccao_ms=elapsed_ms, sobreposicoes=sobreposicoes)) + "\n")
            quadros += 1
            total_deteccao_ms += elapsed_ms
            counter.atualizar(cows)
            if quadros == 1 or quadros % 30 == 0:
                registros.flush()
                salvar()
                print(f"SAHI quadro={quadros} agora={len(cows)} pico={counter.pico} "
                      f"ids_confirmados={counter.distintos(args.min_frames)} "
                      f"pares_sobrepostos={len(sobreposicoes)} deteccao_ms={elapsed_ms:.1f}", flush=True)
            if not args.sem_video:
                # Renderiza todas as caixas aceitas, incluindo as ainda sem ID confirmado.
                draw = []
                for cow in cows:
                    draw.append([*cow.xyxy, cow.id if cow.id is not None else -1, cow.conf, 0])
                result = Results(frame, path=args.video, names={0: "cow"},
                                 boxes=np.asarray(draw, dtype=np.float32).reshape(-1, 7))
                plotted = result.plot()
                height, width = plotted.shape[:2]
                if width > args.largura:
                    plotted = cv2.resize(plotted, (args.largura, round(height * args.largura / width)))
                cv2.rectangle(plotted, (0, 0), (plotted.shape[1], 95), (20, 20, 20), -1)
                lines = [f"{Path(args.modelo).stem} + SAHI | conf {args.conf} | recortes {args.slice_size}px | {elapsed_ms:.0f} ms",
                    f"Agora: {len(cows)} | Pico: {counter.pico} | IDs >= {args.min_frames} obs: {counter.distintos(args.min_frames)}"]
                for y, text in zip((30, 68), lines):
                    cv2.putText(plotted, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 255, 100), 2)
                ok, jpeg = cv2.imencode(".jpg", plotted, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if not ok:
                    raise RuntimeError("Falha ao codificar JPEG.")
                canal.write(struct.pack("!I", jpeg.nbytes))
                canal.write(jpeg.tobytes())
                canal.flush()
                deadline = max(deadline + 1 / fps, time.monotonic())
                time.sleep(max(0, deadline - time.monotonic()))
            if args.max_frames and quadros >= args.max_frames:
                break
    finally:
        capture.release()
        if registros is not None:
            registros.close()
            salvar()
            print(f"Resumo salvo: {report}; pico={counter.pico}", flush=True)
    if not args.sem_video:
        canal.write(struct.pack("!I", 0))
        canal.flush()


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        pass

#!/usr/bin/env python3
"""Transmite vídeo com detecção RF-DETR na GPU pelo protocolo JPEG do projeto."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import struct
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gado_identifier.rastreamento_rfdetr import RastreamentoRFDETR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("--modelo", required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=768)
    parser.add_argument("--largura", type=int, default=1280)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--tracker", type=Path, default=Path(__file__).resolve().parents[1] / "configs/botsort_rfdetr_estavel.yaml")
    parser.add_argument("--min-frames", type=int, default=15)
    parser.add_argument("--new-track-thresh", type=float, help="Confiança mínima para criar ID; padrão do preset.")
    parser.add_argument("--nms-iou", type=float, default=0.6, help="Remove caixas sobrepostas; 1 desativa.")
    parser.add_argument("--reid", action=argparse.BooleanOptionalAction, default=None,
                        help="Ativa/desativa ReID; exige modelo externo no preset ou --reid-model.")
    parser.add_argument("--reid-model", help="Modelo externo de aparência; ativa ReID.")
    parser.add_argument("--appearance-thresh", type=float, help="Similaridade mínima de aparência, entre 0 e 1.")
    parser.add_argument("--proximity-thresh", type=float, help="IoU mínimo antes de usar aparência, entre 0 e 1.")
    parser.add_argument("--inicio", type=float, default=0, help="Segundo inicial do vídeo.")
    parser.add_argument("--sem-video", action="store_true", help="Só calcula e salva contagem; não transmite JPEG.")
    parser.add_argument("--sem-limite-fps", action="store_true", help="Processa tão rápido quanto possível.")
    parser.add_argument("--resumo", type=Path)
    args = parser.parse_args()
    if (not 0 <= args.conf <= 1 or args.imgsz <= 0 or args.imgsz % 32 or args.largura <= 0
            or args.min_frames < 1 or not 0 < args.nms_iou <= 1
            or not math.isfinite(args.inicio) or args.inicio < 0 or args.max_frames < 0
            or (args.new_track_thresh is not None and not 0 <= args.new_track_thresh <= 1)):
        parser.error("Limiar em [0,1], largura positiva e imgsz múltiplo positivo de 32.")
    for value in (args.appearance_thresh, args.proximity_thresh):
        if value is not None and not 0 <= value <= 1:
            parser.error("Limiares ReID devem estar em [0,1].")
    if args.reid is False and args.reid_model:
        parser.error("--no-reid não pode ser combinado com --reid-model.")
    canal = sys.stdout.buffer
    sys.stdout = sys.stderr

    import cv2
    import torch
    from PIL import Image
    from rfdetr import RFDETR

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponível no computador remoto")
    torch.set_num_threads(4)
    gpu = torch.cuda.get_device_name(0)
    model = RFDETR.from_checkpoint(args.modelo, device="cuda", resolution=args.imgsz)
    model.inference(compile=False, dtype=torch.float16)
    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        raise RuntimeError(f"Vídeo não pôde ser aberto: {args.video}")
    fps_source = capture.get(cv2.CAP_PROP_FPS)
    if not 0 < fps_source < 240:
        fps_source = 25
    if args.inicio:
        capture.set(cv2.CAP_PROP_POS_MSEC, args.inicio * 1000)
    rastreio = RastreamentoRFDETR(args.tracker, args.conf, args.min_frames, fps_source,
                                 args.new_track_thresh, args.nms_iou, args.reid, args.reid_model,
                                 args.appearance_thresh, args.proximity_thresh)
    print(f"ReID: {bool(rastreio.options.get('with_reid'))}; encoder={rastreio.options.get('model')}", flush=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    resumo = args.resumo or Path(__file__).resolve().parents[1] / "saidas/contagens" / f"rfdetr_{stamp}.json"
    resumo.parent.mkdir(parents=True, exist_ok=True)

    def salvar_resumo(completo=False):
        resumo.write_text(json.dumps(dict(video=args.video, modelo=args.modelo,
            tracker=str(args.tracker), conf=args.conf, min_frames=args.min_frames,
            imgsz=args.imgsz, nms_iou=args.nms_iou, tracker_options=rastreio.options,
            inicio_s=args.inicio, fps_fonte=fps_source, gpu=gpu,
            inferencia_ms_medio=inference_total_ms / index if index else None,
            processamento_fps=index / processing_seconds if processing_seconds else None,
            medicao="Decodificação, inferência e rastreamento; exclui desenho, JPEG, rede e espera",
            diagnostico=rastreio.diagnostico(),
            quadros=index, completo=completo, unicos_estimados=rastreio.unicos,
            pico=peak, frames_por_id=rastreio.contagem.frames_por_id), indent=2), encoding="utf-8")

    peak = index = 0
    inference_total_ms = processing_seconds = 0.0
    completo = False
    deadline = time.monotonic()
    try:
        while True:
            frame_start = time.perf_counter()
            ok, frame = capture.read()
            if not ok:
                completo = True
                break
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if index == 0:
                for _ in range(3):
                    model.predict(image, threshold=min(args.conf, rastreio.low_conf), shape=(args.imgsz, args.imgsz))
                torch.cuda.synchronize()
                deadline = time.monotonic()
                frame_start = time.perf_counter()
            torch.cuda.synchronize()
            start = time.perf_counter()
            detections = model.predict(image, threshold=min(args.conf, rastreio.low_conf), shape=(args.imgsz, args.imgsz))
            torch.cuda.synchronize()
            inference_ms = (time.perf_counter() - start) * 1000
            inference_total_ms += inference_ms
            cows = rastreio.atualizar(detections, frame)
            peak = max(peak, len(cows))
            index += 1
            processing_seconds += time.perf_counter() - frame_start
            if index == 1 or index % 100 == 0:
                salvar_resumo()
                print(f"RF-DETR quadro={index} unicos_estimados={rastreio.unicos} agora={len(cows)} pico={peak} inferencia_ms={inference_ms:.1f}", flush=True)
            if args.sem_video:
                if args.max_frames and index >= args.max_frames:
                    break
                continue
            height, width = frame.shape[:2]
            scale = min(1, args.largura / width)
            if scale < 1:
                frame = cv2.resize(frame, (round(width * scale), round(height * scale)))
            for cow in cows:
                x1, y1, x2, y2 = (round(float(v) * scale) for v in cow.xyxy)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (50, 230, 100), 2)
                label = f"ID {cow.id}" if cow.id is not None else "confirmando"
                cv2.putText(frame, f"{label} {cow.conf:.2f}", (x1, max(105, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (50, 230, 100), 1, cv2.LINE_AA)
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 95), (20, 20, 20), -1)
            reid_label = "ReID ON" if rastreio.options.get("with_reid") else "ReID OFF"
            lines = [f"RF-DETR Small | {gpu} | GPU: {inference_ms:.0f} ms | {args.imgsz}px | {reid_label}",
                     f"Unicos estimados: {rastreio.unicos} | Agora: {len(cows)} | Pico: {peak} | ID valido >= {args.min_frames} quadros"]
            for y, text in zip((30, 68), lines):
                cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 255, 100), 2, cv2.LINE_AA)
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                raise RuntimeError("Falha ao codificar quadro")
            canal.write(struct.pack("!I", jpeg.nbytes))
            canal.write(jpeg.tobytes())
            canal.flush()
            if args.max_frames and index >= args.max_frames:
                break
            if not args.sem_limite_fps:
                deadline = max(deadline + 1 / fps_source, time.monotonic())
                time.sleep(max(0, deadline - time.monotonic()))
    finally:
        capture.release()
        salvar_resumo(completo)
        print(f"Contagem salva: {resumo}", flush=True)
    if not args.sem_video:
        canal.write(struct.pack("!I", 0))
        canal.flush()


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        pass

#!/usr/bin/env python3
"""Exibe localmente a inferencia recebida de uma GPU remota via SSH."""

import argparse
import math
import os
import queue
import shlex
import struct
import subprocess
import threading
import time
from pathlib import Path


def ler_exato(canal, tamanho):
    dados = bytearray()
    while len(dados) < tamanho:
        trecho = canal.read(tamanho - len(dados))
        if not trecho:
            raise EOFError("A transmissao terminou antes de completar um quadro")
        dados.extend(trecho)
    return dados


def receber(canal, quadros, erros, fim, incluir_indice=False):
    try:
        while True:
            if incluir_indice:
                indice, tamanho = struct.unpack("!II", ler_exato(canal, 8))
            else:
                tamanho = struct.unpack("!I", ler_exato(canal, 4))[0]
                indice = None
            if tamanho == 0:
                break
            if tamanho > 16 * 1024 * 1024:
                raise ValueError("Quadro excede o limite de 16 MB")
            quadro = ler_exato(canal, tamanho)
            # Uma janela lenta nao acumula atraso na transmissao.
            try:
                quadros.get_nowait()
            except queue.Empty:
                pass
            quadros.put_nowait((indice, quadro) if incluir_indice else quadro)
    except Exception as exc:
        erros.append(str(exc))
    finally:
        fim.set()


def ampliar_video(frame, zoom, centro):
    """Amplia só a área do vídeo, preservando o painel de contagem remoto."""
    import cv2

    if zoom <= 1:
        return frame.copy()
    altura, largura = frame.shape[:2]
    topo = min(95, altura // 4)
    area_altura = altura - topo
    w, h = max(1, round(largura / zoom)), max(1, round(area_altura / zoom))
    x = min(max(round(centro[0] * largura - w / 2), 0), largura - w)
    y = min(max(round(centro[1] * area_altura - h / 2), 0), area_altura - h)
    result = frame.copy()
    result[topo:] = cv2.resize(frame[topo + y:topo + y + h, x:x + w], (largura, area_altura))
    return result


def escolher_linha_solo(video, inicio):
    import cv2

    captura = cv2.VideoCapture(str(video))
    try:
        if inicio:
            captura.set(cv2.CAP_PROP_POS_MSEC, inicio * 1000)
        ok, quadro = captura.read()
    finally:
        captura.release()
    if not ok:
        raise ValueError(f"Quadro de referência inacessível em {video}")
    altura, largura = quadro.shape[:2]
    escala = min(1, 1100 / largura, 650 / altura)
    quadro = cv2.resize(quadro, (round(largura * escala), round(altura * escala)))
    altura, largura = quadro.shape[:2]
    pontos = []
    janela = "Linha no solo - clique A e B | Enter confirma | R refaz | Esc cancela"

    def clicar(evento, x, y, _flags, _param):
        if evento == cv2.EVENT_LBUTTONDOWN:
            if len(pontos) == 2:
                pontos.clear()
            pontos.append((x, y))

    cv2.namedWindow(janela, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(janela, clicar)
    try:
        while True:
            imagem = quadro.copy()
            for rotulo, ponto in zip("AB", pontos):
                cv2.circle(imagem, ponto, 5, (255, 220, 40), -1)
                cv2.putText(imagem, rotulo, (ponto[0] + 8, ponto[1] + 6),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 220, 40), 2)
            if len(pontos) == 2:
                cv2.line(imagem, *pontos, (255, 220, 40), 2)
            cv2.imshow(janela, imagem)
            tecla = cv2.waitKey(30) & 0xff
            try:
                aberta = cv2.getWindowProperty(janela, cv2.WND_PROP_VISIBLE) >= 1
            except cv2.error:
                aberta = False
            if tecla == 27 or not aberta:
                return None
            if tecla in (ord("r"), ord("R")):
                pontos.clear()
            if tecla in (10, 13) and len(pontos) == 2 and pontos[0] != pontos[1]:
                return ",".join(f"{valor:.6f}" for x, y in pontos
                                for valor in (x / largura, y / altura))
    finally:
        try:
            cv2.destroyWindow(janela)
        except cv2.error:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="usuario@IP_TAILSCALE")
    parser.add_argument("--python-remoto", required=True)
    parser.add_argument("--script-remoto", required=True)
    parser.add_argument("--video-remoto", required=True)
    parser.add_argument("--video-original", type=Path,
                        help="Mostra o vídeo local original ao lado do resultado YOLO.")
    parser.add_argument("--modelo-remoto", required=True)
    parser.add_argument("--tracker-remoto", help="Necessário nos servidores YOLO/SAHI; opcional no RF-DETR.")
    parser.add_argument("--backend", choices=("yolo", "rfdetr", "sahi"), default="yolo")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, help="Resolução de inferência; padrão do servidor.")
    parser.add_argument("--vid-stride", type=int, default=1,
                        help="YOLO/RF-DETR: analisa um quadro a cada N quadros da fonte.")
    parser.add_argument("--adaptive", action="store_true",
                        help="YOLO: adapta a amostragem ao movimento local da cena.")
    parser.add_argument("--iou", type=float, default=0.7,
                        help="YOLO: IoU para supressão de caixas (NMS).")
    parser.add_argument("--count-line", help="YOLO: linha x1,y1,x2,y2 normalizada para contagem.")
    linha = parser.add_mutually_exclusive_group()
    linha.add_argument("--ground-line", help="RF-DETR: linha no solo x1,y1,x2,y2 normalizada.")
    linha.add_argument("--pick-ground-line", type=Path,
                       help="RF-DETR: escolha os dois pontos no vídeo local correspondente.")
    parser.add_argument("--class-id", type=int,
                        help="RF-DETR: classe do checkpoint, por exemplo 1 para DroneMegaDetector.")
    parser.add_argument("--count-region", help="YOLO: região retangular x1,y1,x2,y2 normalizada.")
    parser.add_argument("--overlap-iou", type=float, default=0.5)
    parser.add_argument("--overlap-ios", type=float, default=0.85)
    parser.add_argument("--report-remoto", help="YOLO: caminho remoto para relatório JSONL por quadro.")
    parser.add_argument("--report-local", type=Path,
                        help="YOLO: baixa o JSONL remoto neste caminho local ao terminar.")
    parser.add_argument("--min-frames", type=int, default=15, help="SAHI/RF-DETR: observações mínimas por ID para contar.")
    parser.add_argument("--slice-size", type=int, default=512, help="SAHI: lado do recorte em pixels originais.")
    parser.add_argument("--overlap", type=float, default=0.2, help="SAHI: fração de sobreposição entre recortes.")
    parser.add_argument("--match-threshold", type=float, default=0.5, help="SAHI: limiar IOS para combinar caixas.")
    parser.add_argument("--new-track-thresh", type=float, help="RF-DETR: confiança mínima para criar novo ID.")
    parser.add_argument("--nms-iou", type=float, default=0.6, help="RF-DETR: limiar para remover caixas sobrepostas.")
    parser.add_argument("--reid", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--reid-model", help="RF-DETR: caminho remoto do modelo externo de aparência.")
    parser.add_argument("--appearance-thresh", type=float)
    parser.add_argument("--proximity-thresh", type=float)
    parser.add_argument("--inicio", type=float, default=0, help="SAHI/RF-DETR: iniciar neste segundo do vídeo.")
    parser.add_argument("--max-frames", type=int, default=0, help="SAHI/RF-DETR: limitar quadros; 0 processa até o fim.")
    parser.add_argument("--zoom", type=float, default=1, help="Zoom visual inicial, entre 1 e 8.")
    parser.add_argument("--fullscreen", action="store_true",
                        help="Abre a janela de vídeo em tela cheia.")
    parser.add_argument("--log", type=Path, default=Path("saidas/gpu_remota.log"))
    args = parser.parse_args()
    if not math.isfinite(args.zoom) or not 1 <= args.zoom <= 8:
        parser.error("--zoom deve estar entre 1 e 8.")
    if args.vid_stride < 1 or (args.backend == "sahi" and args.vid_stride != 1):
        parser.error("--vid-stride >= 1 está disponível em YOLO e RF-DETR.")
    if args.backend != "rfdetr" and (args.ground_line or args.pick_ground_line or args.class_id is not None):
        parser.error("--ground-line, --pick-ground-line e --class-id exigem RF-DETR.")
    if args.class_id is not None and args.class_id < 0:
        parser.error("--class-id deve ser não negativo.")
    if args.adaptive and args.backend != "yolo":
        parser.error("--adaptive só está disponível no backend YOLO.")
    if args.adaptive and args.vid_stride != 1:
        parser.error("Use --adaptive ou --vid-stride; não combine os dois.")
    if args.backend in {"yolo", "sahi"} and not args.tracker_remoto:
        parser.error("Informe --tracker-remoto para o servidor YOLO/SAHI.")
    if args.video_original and args.backend != "yolo":
        parser.error("--video-original está disponível no backend YOLO.")
    if args.report_local and args.backend != "yolo":
        parser.error("--report-local está disponível no backend YOLO.")
    if args.backend == "sahi" and (args.slice_size <= 0 or not 0 <= args.overlap < 1
                                  or not 0 < args.match_threshold <= 1 or args.min_frames < 1):
        parser.error("Confira os parâmetros dos recortes SAHI e --min-frames.")
    if args.backend in {"sahi", "rfdetr"} and (args.max_frames < 0
            or not math.isfinite(args.inicio) or args.inicio < 0):
        parser.error("--max-frames e --inicio precisam ser não negativos e finitos.")

    import cv2
    import numpy as np

    if args.pick_ground_line:
        try:
            args.ground_line = escolher_linha_solo(args.pick_ground_line, args.inicio)
        except ValueError as erro:
            parser.error(str(erro))
        if args.ground_line is None:
            return
        print(f"Linha selecionada: --ground-line {args.ground_line}", flush=True)

    captura_original = None
    if args.video_original:
        captura_original = cv2.VideoCapture(str(args.video_original))
        if not captura_original.isOpened():
            parser.error(f"Vídeo original não pôde ser aberto: {args.video_original}")

    remoto = [args.python_remoto, "-u", args.script_remoto,
              args.video_remoto, "--modelo", args.modelo_remoto, "--conf", str(args.conf)]
    report_remoto = args.report_remoto
    if args.report_local and not report_remoto:
        report_remoto = f"/tmp/gado_identifier_report_{os.getpid()}.jsonl"
    if args.backend == "sahi":
        remoto.extend(["--slice-size", str(args.slice_size), "--overlap", str(args.overlap),
                       "--match-threshold", str(args.match_threshold), "--min-frames", str(args.min_frames),
                       "--inicio", str(args.inicio), "--max-frames", str(args.max_frames)])
    if args.backend == "rfdetr":
        remoto = ["env", "PYTHONNOUSERSITE=1", *remoto]
        remoto.extend(["--min-frames", str(args.min_frames)])
        remoto.extend(["--nms-iou", str(args.nms_iou), "--inicio", str(args.inicio)])
        remoto.extend(["--max-frames", str(args.max_frames)])
        if args.vid_stride != 1:
            remoto.extend(["--vid-stride", str(args.vid_stride)])
        if args.ground_line:
            remoto.extend(["--ground-line", args.ground_line])
        if args.class_id is not None:
            remoto.extend(["--class-id", str(args.class_id)])
        if args.new_track_thresh is not None:
            remoto.extend(["--new-track-thresh", str(args.new_track_thresh)])
        if args.reid is not None:
            remoto.append("--reid" if args.reid else "--no-reid")
        for option, value in (("--reid-model", args.reid_model),
                              ("--appearance-thresh", args.appearance_thresh),
                              ("--proximity-thresh", args.proximity_thresh)):
            if value is not None:
                remoto.extend([option, str(value)])
    if args.backend == "yolo":
        remoto.extend(["--vid-stride", str(args.vid_stride)])
        remoto.extend(["--iou", str(args.iou), "--overlap-iou", str(args.overlap_iou),
                       "--overlap-ios", str(args.overlap_ios)])
        if args.adaptive:
            remoto.append("--adaptive")
        for option, value in (("--count-line", args.count_line),
                              ("--count-region", args.count_region),
                              ("--report", report_remoto)):
            if value:
                remoto.extend([option, value])
    if args.tracker_remoto:
        remoto.extend(["--tracker", args.tracker_remoto])
    if args.video_original:
        remoto.append("--frame-index")
    if args.imgsz:
        remoto.extend(["--imgsz", str(args.imgsz)])
    comando = shlex.join(remoto)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    janela = f"Vídeo original + detecções - GPU remota" if args.video_original else f"Contador de Gado - {args.backend.upper()} - GPU remota"
    quadros = queue.Queue(maxsize=1)
    erros = []
    fim = threading.Event()
    with args.log.open("w") as log:
        processo = subprocess.Popen(
            ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
             "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3",
             args.host, comando], stdout=subprocess.PIPE, stderr=log,
        )
        try:
            threading.Thread(target=receber, args=(processo.stdout, quadros, erros, fim),
                             daemon=True, kwargs={"incluir_indice": args.video_original is not None}).start()
            cv2.namedWindow(janela, cv2.WINDOW_NORMAL)
            if args.fullscreen:
                cv2.setWindowProperty(janela, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            else:
                cv2.resizeWindow(janela, 1920 if args.video_original else 1280, 720)
            frame = np.zeros((540, 1920, 3) if args.video_original else (720, 1280, 3), dtype=np.uint8)
            cv2.putText(frame, "Conectando a GPU remota...", (60, 300),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (80, 255, 100), 2)
            pausado = False
            terminou = False
            recebidos = 0
            zoom = args.zoom
            centro = [0.5, 0.5]
            original_indice = -1
            inicio_janela = time.monotonic()
            while True:
                if not pausado:
                    try:
                        item = quadros.get_nowait()
                        if args.video_original:
                            indice_quadro, jpeg = item
                        else:
                            jpeg = item
                        decodificado = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if decodificado is None:
                            raise ValueError("JPEG invalido recebido")
                        frame = decodificado
                        recebidos += 1
                        if captura_original is not None:
                            alvo = max(0, indice_quadro - 1)
                            if alvo <= original_indice:
                                captura_original.set(cv2.CAP_PROP_POS_FRAMES, alvo)
                                original_indice = alvo - 1
                            ok_original, original = True, None
                            while original_indice < alvo and ok_original:
                                ok_original, original = captura_original.read()
                                if ok_original:
                                    original_indice += 1
                            if ok_original:
                                altura_painel = 540
                                largura_painel = round(original.shape[1] * altura_painel / original.shape[0])
                                original = cv2.resize(original, (largura_painel, altura_painel))
                                detectado = cv2.resize(decodificado, (largura_painel, altura_painel))
                                cv2.rectangle(original, (0, 0), (largura_painel, 42), (20, 20, 20), -1)
                                cv2.putText(original, f"Original | quadro {indice_quadro}", (12, 29),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
                                cv2.rectangle(detectado, (0, 0), (largura_painel, 42), (20, 20, 20), -1)
                                cv2.putText(detectado, f"YOLO | quadro {indice_quadro}", (12, 29),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 255, 100), 2, cv2.LINE_AA)
                                frame = np.hstack((original, detectado))
                        if recebidos == 1:
                            print("Video recebido da GPU; janela exibindo deteccoes.", flush=True)
                    except queue.Empty:
                        if fim.is_set() and not terminou:
                            terminou = True
                            mensagem = erros[0] if erros else "Fim do video. Q/ESC para fechar."
                            print(mensagem, flush=True)
                            print(f"Log remoto: {args.log}", flush=True)
                            cv2.putText(frame, "Transmissao encerrada. Q/ESC para fechar.", (20, 125),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
                exibido = ampliar_video(frame, zoom, centro)
                cv2.putText(exibido, f"Zoom {zoom:.1f}x | +/- zoom | setas ou WASD mover | 0 reset",
                            (12, exibido.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (0, 255, 255), 2, cv2.LINE_AA)
                if pausado:
                    cv2.putText(exibido, "PAUSADO - ESPACO para voltar ao vivo", (20, 125),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
                cv2.imshow(janela, exibido)
                tecla_completa = cv2.waitKeyEx(10)
                tecla = tecla_completa & 0xFF
                if (args.fullscreen and recebidos == 0
                        and time.monotonic() - inicio_janela < 3
                        and tecla in (27, ord("q"), ord("Q"))):
                    tecla = 0
                if tecla in (27, ord("q"), ord("Q")):
                    break
                if tecla == ord(" "):
                    pausado = not pausado
                if tecla in (ord("+"), ord("=")):
                    zoom = min(8, zoom * 1.25)
                elif tecla in (ord("-"), ord("_")):
                    zoom = max(1, zoom / 1.25)
                elif tecla == ord("0"):
                    zoom, centro = 1, [0.5, 0.5]
                elif tecla == ord("a") or tecla_completa in (65361, 2424832):
                    centro[0] = max(0.5 / zoom, centro[0] - 0.1 / zoom)
                elif tecla == ord("d") or tecla_completa in (65363, 2555904):
                    centro[0] = min(1 - 0.5 / zoom, centro[0] + 0.1 / zoom)
                elif tecla == ord("w") or tecla_completa in (65362, 2490368):
                    centro[1] = max(0.5 / zoom, centro[1] - 0.1 / zoom)
                elif tecla == ord("s") or tecla_completa in (65364, 2621440):
                    centro[1] = min(1 - 0.5 / zoom, centro[1] + 0.1 / zoom)
                try:
                    visivel = cv2.getWindowProperty(janela, cv2.WND_PROP_VISIBLE)
                except cv2.error:
                    # O backend Qt pode destruir a janela antes desta consulta.
                    if args.fullscreen:
                        visivel = 1
                    else:
                        break
                if not args.fullscreen and visivel < 1:
                    break
        finally:
            if processo.poll() is None:
                processo.terminate()
                try:
                    processo.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    processo.kill()
                    processo.wait()
            processo.stdout.close()
            cv2.destroyAllWindows()
            if captura_original is not None:
                captura_original.release()
            if args.report_local and processo.returncode == 0:
                args.report_local.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(["scp", f"{args.host}:{report_remoto}", str(args.report_local)],
                               check=True)
                print(f"Relatório de sobreposições: {args.report_local}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Processa na GPU e envia JPEGs com prefixo de tamanho pelo stdout do SSH."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import struct
import sys
import tempfile
import time


def parse_quadrilatero(value, nome):
    """Lê quatro coordenadas normalizadas x1,y1,x2,y2."""
    try:
        pontos = tuple(float(v.strip()) for v in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{nome}: use x1,y1,x2,y2") from exc
    if len(pontos) != 4 or any(not 0 <= p <= 1 for p in pontos):
        raise argparse.ArgumentTypeError(f"{nome}: informe quatro valores entre 0 e 1")
    return pontos


@dataclass
class CaixaGado:
    xyxy: tuple[float, float, float, float]
    conf: float
    id: int | None


def caixas_gado(boxes, names):
    """Extrai as caixas de gado do bloco de detecções já na CPU."""
    caixas = []
    for x1, y1, x2, y2, *rastreamento, conf, classe in boxes.data.tolist():
        if names[int(classe)] == "cow":
            tid = int(rastreamento[0]) if rastreamento else None
            caixas.append(CaixaGado((x1, y1, x2, y2), conf, tid))
    return caixas


def medir_sobreposicoes(boxes, limiar_iou, limiar_ios):
    """Marca pares quase duplicados para inspeção; não remove caixas de vacas vizinhas."""
    suspeitas = set()
    pares = []
    for i, a in enumerate(boxes):
        ax1, ay1, ax2, ay2 = a.xyxy
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        for j in range(i + 1, len(boxes)):
            b = boxes[j]
            bx1, by1, bx2, by2 = b.xyxy
            area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
            inter = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
            if not area_a or not area_b or not inter:
                continue
            iou = inter / (area_a + area_b - inter)
            ios = inter / min(area_a, area_b)
            if iou >= limiar_iou or ios >= limiar_ios:
                suspeitas.update((i, j))
                pares.append({"a": i, "b": j,
                              "id_a": a.id, "id_b": b.id,
                              "xyxy_a": [round(v, 1) for v in a.xyxy],
                              "xyxy_b": [round(v, 1) for v in b.xyxy],
                              "conf_a": round(a.conf, 4),
                              "conf_b": round(b.conf, 4),
                              "iou": round(iou, 4), "ios": round(ios, 4)})
    return suspeitas, pares


class ContadorEvento:
    """Conta entradas únicas por ID numa linha ou retângulo normalizado."""
    def __init__(self, linha=None, regiao=None):
        self.linha, self.regiao = linha, regiao
        self.lado_anterior = {}
        self.dentro_anterior = {}
        self.contados = set()
        self.total = 0

    def atualizar(self, boxes, width, height):
        if self.linha is None and self.regiao is None:
            return
        for box in boxes:
            if box.id is None:
                continue
            tid = box.id
            x1, y1, x2, y2 = box.xyxy
            cx, cy = (x1 + x2) / (2 * width), (y1 + y2) / (2 * height)
            entrou = False
            if self.linha:
                ax, ay, bx, by = self.linha
                lado = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
                lado = 0 if abs(lado) < 0.002 else (1 if lado > 0 else -1)
                anterior = self.lado_anterior.get(tid, 0)
                entrou |= bool(lado and anterior and lado != anterior)
                if lado:
                    self.lado_anterior[tid] = lado
            if self.regiao:
                ax, ay, bx, by = self.regiao
                dentro = min(ax, bx) <= cx <= max(ax, bx) and min(ay, by) <= cy <= max(ay, by)
                entrou |= dentro and not self.dentro_anterior.get(tid, False)
                self.dentro_anterior[tid] = dentro
            if entrou and tid not in self.contados:
                self.contados.add(tid)
                self.total += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("--modelo", required=True)
    parser.add_argument("--tracker", required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--largura", type=int, default=1280)
    parser.add_argument("--frame-index", action="store_true",
                        help="Inclui o índice do quadro no protocolo de saída.")
    parser.add_argument("--vid-stride", type=int, default=1,
                        help="Processa um quadro a cada N quadros da fonte.")
    parser.add_argument("--adaptive", action="store_true",
                        help="Processa cada quadro com movimento local; pula alternadamente em cenas estáveis.")
    parser.add_argument("--iou", type=float, default=0.7,
                        help="IoU do NMS YOLO (menor remove mais caixas sobrepostas).")
    parser.add_argument("--count-line", type=lambda s: parse_quadrilatero(s, "--count-line"),
                        help="Linha de contagem x1,y1,x2,y2 em coordenadas normalizadas.")
    parser.add_argument("--count-region", type=lambda s: parse_quadrilatero(s, "--count-region"),
                        help="Retângulo de entrada x1,y1,x2,y2 normalizado.")
    parser.add_argument("--overlap-iou", type=float, default=0.5)
    parser.add_argument("--overlap-ios", type=float, default=0.85)
    parser.add_argument("--report", type=Path,
                        help="JSONL opcional com contagem e pares de caixas suspeitos por quadro.")
    args = parser.parse_args()
    if args.vid_stride < 1 or not 0 < args.iou <= 1:
        parser.error("--vid-stride deve ser >= 1 e --iou deve estar em (0,1].")
    if args.adaptive and args.vid_stride != 1:
        parser.error("Use --adaptive ou --vid-stride; não combine os dois.")
    if not 0 <= args.overlap_iou <= 1 or not 0 <= args.overlap_ios <= 1:
        parser.error("Os limiares de sobreposição devem estar entre 0 e 1.")

    # Reserva stdout exclusivamente ao protocolo; bibliotecas podem imprimir logs.
    canal = sys.stdout.buffer
    sys.stdout = sys.stderr
    # Permite dependencias isoladas ao lado do script em ambientes sem escrita.
    dependencias = Path(__file__).resolve().parent / "deps"
    if dependencias.is_dir():
        sys.path.insert(0, str(dependencias))
    import cv2
    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponivel no computador remoto")
    gpu = torch.cuda.get_device_name(0)
    print(f"Processando com {gpu}", flush=True)
    modelo = YOLO(args.modelo)
    captura = cv2.VideoCapture(args.video)
    fps_video = captura.get(cv2.CAP_PROP_FPS) or 25
    captura.release()
    tracker = args.tracker
    tracker_temp = None
    if args.vid_stride > 1:
        import yaml

        config = yaml.safe_load(Path(args.tracker).read_text(encoding="utf-8"))
        if "track_buffer" in config:
            config["track_buffer"] = max(
                1, round(config["track_buffer"] * fps_video / 30 / args.vid_stride))
        tracker_temp = tempfile.TemporaryDirectory(prefix="gado_tracker_")
        tracker = str(Path(tracker_temp.name) / Path(args.tracker).name)
        Path(tracker).write_text(yaml.safe_dump(config), encoding="utf-8")
    ids = set()
    pico = 0
    anterior = None
    prazo = None
    opcoes_track = dict(device=0, quantize=16, imgsz=args.imgsz, conf=args.conf,
                        iou=args.iou, tracker=tracker, persist=True,
                        verbose=False, save=False)
    if args.adaptive:
        amostragem = {"quadros_fonte": 0}
        def resultados_adaptativos():
            cap = cv2.VideoCapture(args.video)
            anterior = None
            pular = False
            quadro = 0
            try:
                while True:
                    ok, imagem = cap.read()
                    if not ok:
                        break
                    quadro += 1
                    amostragem["quadros_fonte"] = quadro
                    pequeno = cv2.cvtColor(cv2.resize(imagem, (320, 180)), cv2.COLOR_BGR2GRAY)
                    movimento_local = float("inf")
                    if anterior is not None:
                        fluxo = cv2.calcOpticalFlowFarneback(anterior, pequeno, None,
                            0.5, 2, 15, 2, 5, 1.1, 0)
                        global_x = float(np.median(fluxo[..., 0]))
                        global_y = float(np.median(fluxo[..., 1]))
                        residual = fluxo - (global_x, global_y)
                        movimento_local = float(np.median(np.linalg.norm(residual, axis=2)))
                    anterior = pequeno
                    if movimento_local >= 0.8:
                        inferir = True
                        pular = False
                    elif pular:
                        inferir = False
                        pular = False
                    else:
                        inferir = True
                        pular = True
                    if inferir:
                        yield quadro, modelo.track(source=imagem, **opcoes_track)[0]
            finally:
                cap.release()
    else:
        resultados = modelo.track(source=args.video, stream=True,
                                  vid_stride=args.vid_stride, **opcoes_track)
        resultados_adaptativos = lambda: (
            ((i - 1) * args.vid_stride + 1, r) for i, r in enumerate(resultados, 1))

    import numpy as np
    contador_evento = ContadorEvento(args.count_line, args.count_region)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
    conteudo_relatorio = args.report.open("w", encoding="utf-8") if args.report else None
    quadro_anterior = None
    total_suspeitas = 0
    total_quadros = 0
    for indice_fonte, resultado in resultados_adaptativos():
        total_quadros += 1
        agora = time.monotonic()
        fps = 0 if anterior is None else 1 / max(agora - anterior, 1e-6)
        anterior = agora
        # A contagem e o desenho reutilizam a mesma cópia das detecções na CPU.
        resultado.boxes = resultado.boxes.cpu()
        caixas = caixas_gado(resultado.boxes, resultado.names)
        altura_fonte, largura_fonte = resultado.orig_img.shape[:2]
        contador_evento.atualizar(caixas, largura_fonte, altura_fonte)
        pico = max(pico, len(caixas))
        ids.update(b.id for b in caixas if b.id is not None)
        frame = resultado.plot()
        if args.count_line:
            ax, ay, bx, by = args.count_line
            cv2.line(frame, (int(ax * largura_fonte), int(ay * altura_fonte)),
                     (int(bx * largura_fonte), int(by * altura_fonte)), (255, 255, 0), 3)
        if args.count_region:
            ax, ay, bx, by = args.count_region
            cv2.rectangle(frame, (int(min(ax, bx) * largura_fonte), int(min(ay, by) * altura_fonte)),
                          (int(max(ax, bx) * largura_fonte), int(max(ay, by) * altura_fonte)),
                          (255, 255, 0), 3)
        suspeitos, pares = medir_sobreposicoes(caixas, args.overlap_iou, args.overlap_ios)
        total_suspeitas += len(pares)
        for pos in suspeitos:
            x1, y1, x2, y2 = map(int, caixas[pos].xyxy)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
        if conteudo_relatorio:
            conteudo_relatorio.write(json.dumps({"quadro": indice_fonte,
                "agora": len(caixas), "pico": pico, "ids": len(ids),
                "eventos_linha_regiao": contador_evento.total,
                "pares_sobrepostos": pares}, ensure_ascii=False) + "\n")
            if total_quadros % 100 == 0:
                conteudo_relatorio.flush()
        altura, largura = frame.shape[:2]
        if largura > args.largura:
            frame = cv2.resize(frame, (args.largura, round(altura * args.largura / largura)))
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 90), (20, 20, 20), -1)
        linhas = [
            f"GPU: {gpu} | {fps:.1f} FPS | quadro {indice_fonte}" + (" | adaptativo" if args.adaptive else f" | stride {args.vid_stride}"),
            f"Agora: {len(caixas)} | Pico: {pico} | IDs: {len(ids)} | Cruzamentos/entradas: {contador_evento.total}",
        ]
        for y, texto in zip((30, 65), linhas):
            cv2.putText(frame, texto, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (80, 255, 100), 2, cv2.LINE_AA)
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            raise RuntimeError("Falha ao codificar quadro")
        if args.frame_index:
            canal.write(struct.pack("!II", indice_fonte, jpeg.nbytes))
        else:
            canal.write(struct.pack("!I", jpeg.nbytes))
        canal.write(jpeg.tobytes())
        canal.flush()
        if total_quadros % 250 == 0:
            print(f"Transmitidos {total_quadros} quadros amostrados; fonte={indice_fonte}; pico={pico}", flush=True)
        # Mantém a velocidade da fonte quando a GPU processa mais rápido.
        intervalo_fonte = args.vid_stride if quadro_anterior is None else indice_fonte - quadro_anterior
        quadro_anterior = indice_fonte
        prazo = max((prazo or agora) + intervalo_fonte / fps_video, agora)
        time.sleep(max(0, prazo - time.monotonic()))
    if args.frame_index:
        canal.write(struct.pack("!II", 0, 0))
    else:
        canal.write(struct.pack("!I", 0))
    canal.flush()
    if conteudo_relatorio:
        conteudo_relatorio.close()
    quadros_fonte = amostragem["quadros_fonte"] if args.adaptive else (indice_fonte if total_quadros else 0)
    print(f"Fim: {total_quadros}/{quadros_fonte} quadros fonte, pico={pico}, eventos={contador_evento.total}, "
          f"pares_sobrepostos={total_suspeitas}", flush=True)
    if tracker_temp is not None:
        tracker_temp.cleanup()


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        # O usuario fechou a janela local.
        pass

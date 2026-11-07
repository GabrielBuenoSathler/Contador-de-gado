#!/usr/bin/env python3
"""Extrai quadros de videos ou gera anotacoes preliminares para revisao."""

import argparse
import json
from pathlib import Path


def extrair(videos, destino, intervalo):
    import cv2

    if intervalo <= 0:
        raise ValueError("O intervalo deve ser positivo")
    destino.mkdir(parents=True, exist_ok=False)
    registros = []
    for grupo, video in enumerate(videos, 1):
        captura = cv2.VideoCapture(str(video))
        fps = captura.get(cv2.CAP_PROP_FPS)
        total = int(captura.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or total <= 0:
            raise ValueError(f"Video invalido: {video}")
        pasta = destino / "images" / f"voo_{grupo:02d}"
        pasta.mkdir(parents=True)
        try:
            for indice in range(0, total, max(1, round(fps * intervalo))):
                captura.set(cv2.CAP_PROP_POS_FRAMES, indice)
                ok, quadro = captura.read()
                if not ok:
                    raise RuntimeError(f"Falha ao ler {video}, quadro {indice}")
                nome = pasta / f"voo_{grupo:02d}_{indice:06d}.jpg"
                if not cv2.imwrite(str(nome), quadro, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise RuntimeError(f"Falha ao salvar {nome}")
                h, w = quadro.shape[:2]
                registros.append(dict(image=str(nome.relative_to(destino)),
                    source=str(video.resolve()), group=f"voo_{grupo:02d}",
                    frame=indice, seconds=round(indice / fps, 3),
                    width=w, height=h, reviewed=False))
        finally:
            captura.release()
    (destino / "manifesto.json").write_text(json.dumps(
        {"status": "unreviewed", "interval_seconds": intervalo, "records": registros},
        indent=2, ensure_ascii=False) + "\n")
    print(f"Extraidos {len(registros)} quadros em resolucao original", flush=True)


def caixa_rotacao_inversa(xyxy, rotacao, largura, altura):
    """Mapeia uma caixa de uma imagem girada no sentido horário ao original."""
    x1, y1, x2, y2 = xyxy
    if rotacao == 0:
        return x1, y1, x2, y2
    if rotacao == 90:
        return y1, altura-x2, y2, altura-x1
    if rotacao == 180:
        return largura-x2, altura-y2, largura-x1, altura-y1
    if rotacao == 270:
        return largura-y2, x1, largura-y1, x2
    raise ValueError("Rotação deve ser 0, 90, 180 ou 270")


def suprimir_duplicadas(caixas, limiar=0.5, metrica="iou"):
    """NMS em coordenadas originais para combinar previsões das rotações."""
    kept = []
    for box in sorted(caixas, key=lambda b: b["confidence"], reverse=True):
        x1, y1, x2, y2 = box["xyxy"]
        area = (x2-x1)*(y2-y1)
        duplicate = False
        for other in kept:
            a, b, c, d = other["xyxy"]
            intersection = max(0, min(x2,c)-max(x1,a))*max(0, min(y2,d)-max(y1,b))
            other_area = (c-a)*(d-b)
            denominator = min(area, other_area) if metrica == "ios" else area+other_area-intersection
            if denominator > 0 and intersection/denominator > limiar:
                duplicate = True
                break
        if not duplicate:
            kept.append(box)
    return kept


def rotular(destino, peso, imgsz=1280, conf=0.15, rotacoes=False, log_every=1):
    import cv2
    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponivel")
    (torch.ones(8, device="cuda") @ torch.ones(8, device="cuda")).item()
    torch.set_num_threads(4)
    manifesto = json.loads((destino / "manifesto.json").read_text())
    modelo = YOLO(peso)
    ids = [i for i, nome in modelo.names.items() if nome == "cow"]
    if not ids:
        raise ValueError("O modelo nao possui a classe cow")
    previsoes = []
    for indice, registro in enumerate(manifesto["records"], 1):
        imagem = destino / registro["image"]
        if rotacoes:
            original = cv2.imread(str(imagem))
            if original is None:
                raise ValueError(f"Imagem inválida: {imagem}")
            altura, largura = original.shape[:2]
            frames = [original, cv2.rotate(original, cv2.ROTATE_90_CLOCKWISE),
                      cv2.rotate(original, cv2.ROTATE_180), cv2.rotate(original, cv2.ROTATE_90_COUNTERCLOCKWISE)]
            results = modelo.predict(frames, device=0, imgsz=imgsz, conf=conf,
                                     classes=ids, rect=False, verbose=False)
            candidates = []
            for angle, result in zip((0, 90, 180, 270), results):
                for box in result.boxes:
                    x1, y1, x2, y2 = caixa_rotacao_inversa(box.xyxy[0].tolist(), angle, largura, altura)
                    xyxy = [max(0, min(largura, x1)), max(0, min(altura, y1)),
                            max(0, min(largura, x2)), max(0, min(altura, y2))]
                    if xyxy[2] > xyxy[0] and xyxy[3] > xyxy[1]:
                        candidates.append(dict(xyxy=xyxy, confidence=float(box.conf[0]), rotation=angle))
            candidates = suprimir_duplicadas(candidates)
            caixas = []
            for b in candidates:
                x1, y1, x2, y2 = b["xyxy"]
                caixas.append(dict(xywhn=[(x1+x2)/(2*largura), (y1+y2)/(2*altura),
                                         (x2-x1)/largura, (y2-y1)/altura], **b))
            quadro = original.copy()
            for b in caixas:
                x1, y1, x2, y2 = map(round, b["xyxy"])
                cv2.rectangle(quadro, (x1,y1), (x2,y2), (0,255,0), 2)
                cv2.putText(quadro, f'cow {b["confidence"]:.2f}', (x1,max(16,y1-4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1, cv2.LINE_AA)
        else:
            resultado = modelo.predict(str(imagem), device=0, imgsz=imgsz,
                conf=conf, classes=ids, verbose=False)[0]
            caixas = [dict(xywhn=b.xywhn[0].tolist(), xyxy=b.xyxy[0].tolist(),
                           confidence=float(b.conf[0])) for b in resultado.boxes]
            quadro = resultado.plot()
        pasta = destino / "draft_labels" / registro["group"]
        pasta.mkdir(parents=True, exist_ok=True)
        linhas = ["0 " + " ".join(f"{v:.10f}" for v in b["xywhn"]) for b in caixas]
        (pasta / (imagem.stem + ".txt")).write_text("\n".join(linhas) + ("\n" if linhas else ""))
        revisao = destino / "previews" / registro["group"]
        revisao.mkdir(parents=True, exist_ok=True)
        h, w = quadro.shape[:2]
        quadro = cv2.resize(quadro, (960, round(h * 960 / w)))
        cv2.imwrite(str(revisao / imagem.name), quadro)
        previsoes.append(dict(image=registro["image"], boxes=caixas))
        if indice == 1 or indice % log_every == 0 or indice == len(manifesto["records"]):
            print(f"{indice}/{len(manifesto['records'])}: {len(caixas)} deteccoes", flush=True)
    (destino / "predictions.json").write_text(json.dumps(dict(
        status="unreviewed", model=str(peso), device=torch.cuda.get_device_name(0),
        imgsz=imgsz, conf=conf, rotations=[0,90,180,270] if rotacoes else [0],
        merge_nms_iou=0.5 if rotacoes else None, predictions=previsoes), indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="acao", required=True)
    extracao = sub.add_parser("extrair")
    extracao.add_argument("videos", nargs="+", type=Path)
    extracao.add_argument("--destino", type=Path, required=True)
    extracao.add_argument("--intervalo", type=float, default=3)
    rotulos = sub.add_parser("rotular")
    rotulos.add_argument("--destino", type=Path, required=True)
    rotulos.add_argument("--modelo", required=True)
    rotulos.add_argument("--imgsz", type=int, default=1280)
    rotulos.add_argument("--conf", type=float, default=0.15)
    rotulos.add_argument("--rotacoes", action="store_true")
    rotulos.add_argument("--log-every", type=int, default=1)
    args = parser.parse_args()
    if args.acao == "extrair":
        extrair(args.videos, args.destino, args.intervalo)
    else:
        if args.imgsz <= 0 or not 0 < args.conf <= 1 or args.log_every <= 0:
            parser.error("Confira --imgsz, --conf e --log-every")
        rotular(args.destino, args.modelo, args.imgsz, args.conf, args.rotacoes, args.log_every)


if __name__ == "__main__":
    main()

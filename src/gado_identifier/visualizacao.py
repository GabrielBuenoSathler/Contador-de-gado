"""Visualização de vídeo e controles de reprodução com OpenCV."""

import argparse
from pathlib import Path

import cv2

from .caminhos import TRACKER_PADRAO
from .contador import ContagemVideo
from .detector import caixas_gado, carregar_modelo, rastrear_video


def desenhar_painel(frame, agora, pico, distintos, brutos):
    """Desenha um painel translucido no topo com os numeros da contagem.

    "Bois" (o pico simultaneo) e a contagem OFICIAL: o maximo de animais
    visiveis ao mesmo tempo. E imune a troca de ID, pois um ID novo criado
    depois que outro sumiu nunca coexiste com o original. Ja "IDs validos"
    e "IDs brutos" sao so diagnostico do rastreador (inflam com troca de ID).
    """
    h, w = frame.shape[:2]
    painel_h = 70
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, painel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    texto = (
        f"Agora: {agora}   |   Bois: {pico}   |   "
        f"IDs validos: {distintos}   |   IDs brutos: {brutos}"
    )
    cv2.putText(
        frame, texto, (15, 45),
        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Visualiza o video com a contagem de gado ao vivo (OpenCV)."
    )
    parser.add_argument("entrada", type=Path, help="Caminho do video.")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confianca minima da deteccao. Padrao: 0.25.")
    parser.add_argument("--modelo", default="yolo12s.pt",
                        help="Peso YOLO. Padrao: yolo12s.pt (maior que o 'n', "
                             "detecta melhor e perde menos o animal -> menos "
                             "troca de ID). Use yolo12n.pt se quiser mais leve.")
    parser.add_argument("--iou", type=float, default=0.5,
                        help="IoU do NMS. Menor (ex.: 0.3) funde caixas sobrepostas "
                             "e evita contar o mesmo animal 2x. Padrao: 0.5.")
    parser.add_argument("--agnostic", action="store_true",
                        help="NMS class-agnostic: funde caixas sobrepostas mesmo de "
                             "classes diferentes. Ajuda contra caixas duplicadas.")
    parser.add_argument("--tracker", default=TRACKER_PADRAO,
                        help="Config do rastreador. Padrao: botsort_gado.yaml "
                             "(BoT-SORT + ReID + GMC, reduz troca de ID). "
                             "Use 'bytetrack.yaml' para o rastreador simples.")
    parser.add_argument("--min-frames", type=int, default=8,
                        help="Quadros minimos que um ID precisa aparecer para ser "
                             "contado como animal distinto. Filtra IDs fantasmas da "
                             "troca de ID, que inflavam a contagem. Padrao: 8.")
    args = parser.parse_args(argv)

    if not args.entrada.is_file():
        parser.error(f"Arquivo nao encontrado: {args.entrada}")

    print(f"Carregando modelo {args.modelo}...")
    modelo = carregar_modelo(args.modelo)

    contagem = ContagemVideo()

    print("Janela aberta. ESC/Q encerra, ESPACO pausa.")
    janela = "Contador de Gado - ao vivo"
    cv2.namedWindow(janela, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(janela, 1280, 720)

    resultados = rastrear_video(
        modelo, args.entrada, args.conf, args.tracker,
        iou=args.iou,
        agnostic_nms=args.agnostic,
    )

    for resultado in resultados:
        frame = resultado.orig_img.copy()

        caixas = list(caixas_gado(resultado))
        agora = contagem.atualizar(caixas)
        for caixa in caixas:
            x1, y1, x2, y2 = map(int, caixa.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            c = float(caixa.conf[0])
            rotulo = f"cow {c:.2f}"
            if caixa.id is not None:
                tid = int(caixa.id)
                rotulo = f"#{tid} {c:.2f}"
            cv2.putText(frame, rotulo, (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)

        distintos = contagem.distintos(args.min_frames)
        desenhar_painel(frame, agora, contagem.pico, distintos, len(contagem.frames_por_id))

        cv2.imshow(janela, frame)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (27, ord("q"), ord("Q")):
            break
        if tecla == ord(" "):
            while True:
                t2 = cv2.waitKey(50) & 0xFF
                if t2 in (ord(" "), 27, ord("q"), ord("Q")):
                    if t2 != ord(" "):
                        tecla = t2
                    break
            if tecla in (27, ord("q"), ord("Q")):
                break

    cv2.destroyAllWindows()
    distintos = contagem.distintos(args.min_frames)
    print(
        f"\nFim. Contagem oficial (pico simultaneo): {contagem.pico} bois | "
        f"IDs validos (>= {args.min_frames} quadros): {distintos} | "
        f"IDs brutos criados: {len(contagem.frames_por_id)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

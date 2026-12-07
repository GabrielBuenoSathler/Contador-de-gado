"""Entrada pelo terminal para contagem em arquivos e pastas."""

import argparse
import csv
import sys
from pathlib import Path

from .caminhos import EXTENSOES_IMAGEM, EXTENSOES_VIDEO, TRACKER_PADRAO
from .contador import contar_em_imagem, contar_em_video, eh_video
from .detector import carregar_modelo


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Conta cabecas de gado em fotos ou videos de pasto (YOLOv8)."
    )
    parser.add_argument(
        "entrada", type=Path, help="Caminho de uma foto, um video ou uma pasta."
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confianca minima da deteccao (0 a 1). Padrao: 0.25.",
    )
    parser.add_argument(
        "--modelo",
        default="yolov8n.pt",
        help="Peso YOLO. Padrao: yolov8n.pt. Use yolov8s.pt/yolov8m.pt p/ mais precisao "
        "(recomendado para drone, onde os animais ficam pequenos).",
    )
    parser.add_argument(
        "--salvar",
        type=Path,
        default=None,
        metavar="PASTA",
        help="Salva nessa pasta as imagens/videos com as caixas desenhadas.",
    )
    parser.add_argument(
        "--tracker",
        default=TRACKER_PADRAO,
        help="Config do rastreador para videos. Padrao: botsort_gado.yaml "
        "(BoT-SORT + ReID + GMC, reduz a troca de ID que inflava a contagem). "
        "Use 'bytetrack.yaml' para o rastreador simples.",
    )
    parser.add_argument(
        "--relatorio-csv", type=Path, default=None, metavar="ARQUIVO",
        help="Grava um CSV com contagens por arquivo.",
    )
    args = parser.parse_args(argv)

    entrada: Path = args.entrada

    # Monta a lista de arquivos (suporta foto, video ou pasta com varios).
    if entrada.is_dir():
        arquivos = sorted(
            p
            for p in entrada.iterdir()
            if p.suffix.lower() in EXTENSOES_IMAGEM | EXTENSOES_VIDEO
        )
    elif entrada.is_file():
        arquivos = [entrada]
    else:
        print(f"Caminho nao encontrado: {entrada}", file=sys.stderr)
        return 1

    if not arquivos:
        print(f"Nenhuma foto ou video encontrado em: {entrada}", file=sys.stderr)
        return 1

    print(f"Carregando modelo {args.modelo}...")
    modelo = carregar_modelo(args.modelo)

    print(f"\nProcessando {len(arquivos)} arquivo(s):\n")
    linhas_relatorio = []
    for arquivo in arquivos:
        if eh_video(arquivo):
            print(f"  [video] {arquivo.name} — rastreando, aguarde...")
            unicos, pico = contar_em_video(
                modelo, arquivo, args.conf, args.salvar, args.tracker
            )
            print(
                f"           {unicos} animais distintos no total "
                f"(pico de {pico} simultaneos num mesmo quadro)"
            )
            linhas_relatorio.append({
                "arquivo": str(arquivo), "modelo": args.modelo,
                "confianca": args.conf, "tipo_contagem": "video_ids_unicos",
                "contagem": unicos, "pico": pico,
            })
        else:
            contagem = contar_em_imagem(modelo, arquivo, args.conf, args.salvar)
            print(f"  [foto]  {arquivo.name}: {contagem} cabeca(s) de gado")
            linhas_relatorio.append({
                "arquivo": str(arquivo), "modelo": args.modelo,
                "confianca": args.conf, "tipo_contagem": "foto_deteccoes_cow",
                "contagem": contagem, "pico": "",
            })

    if args.relatorio_csv:
        args.relatorio_csv.parent.mkdir(parents=True, exist_ok=True)
        campos = ("arquivo", "modelo", "confianca", "tipo_contagem", "contagem", "pico")
        with args.relatorio_csv.open("w", newline="", encoding="utf-8-sig") as arquivo_csv:
            escritor = csv.DictWriter(arquivo_csv, fieldnames=campos)
            escritor.writeheader()
            escritor.writerows(linhas_relatorio)

    if args.salvar:
        print(f"\nResultados anotados salvos em: {args.salvar}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

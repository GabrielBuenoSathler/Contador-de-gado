"""Carregamento do YOLO e acesso comum às detecções."""

from .caminhos import TRACKER_PADRAO, resolver_modelo

CLASSES_GADO = {"cow"}


def carregar_modelo(nome):
    from ultralytics import YOLO

    return YOLO(resolver_modelo(nome))


def caixas_gado(resultado):
    return (
        caixa for caixa in resultado.boxes
        if resultado.names[int(caixa.cls)] in CLASSES_GADO
    )


def rastrear_video(modelo, video, conf, tracker=TRACKER_PADRAO, **opcoes):
    return modelo.track(
        source=str(video), conf=conf, persist=True, stream=True,
        tracker=tracker, verbose=False, **opcoes,
    )

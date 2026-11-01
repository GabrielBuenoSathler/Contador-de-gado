"""Caminhos dos recursos locais do projeto."""

from pathlib import Path

RAIZ_PROJETO = Path(__file__).resolve().parents[2]
TRACKER_PADRAO = str(RAIZ_PROJETO / "configs" / "botsort_gado.yaml")
EXTENSOES_IMAGEM = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
EXTENSOES_VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".flv"}


def resolver_modelo(nome):
    """Respeita caminhos explícitos e busca pesos por nome em modelos/."""
    caminho = Path(nome)
    if caminho.is_file():
        return str(caminho)
    if caminho.parent == Path("."):
        local = RAIZ_PROJETO / "modelos" / caminho.name
        if local.is_file():
            return str(local)
    return str(caminho)

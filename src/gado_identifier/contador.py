"""Regras de contagem para fotos e vídeos."""

from pathlib import Path

from .caminhos import EXTENSOES_VIDEO, TRACKER_PADRAO
from .detector import caixas_gado, rastrear_video


class ContagemVideo:
    """Acumula pico e frequência dos IDs; uma instância por vídeo."""

    def __init__(self):
        self.frames_por_id: dict[int, int] = {}
        self.pico = 0

    def atualizar(self, caixas):
        agora = 0
        vistos = set()
        for caixa in caixas:
            agora += 1
            if caixa.id is not None:
                tid = int(caixa.id)
                if tid not in vistos:
                    self.frames_por_id[tid] = self.frames_por_id.get(tid, 0) + 1
                    vistos.add(tid)
        self.pico = max(self.pico, agora)
        return agora

    def distintos(self, min_frames=1):
        return sum(n >= min_frames for n in self.frames_por_id.values())


def eh_video(caminho: Path) -> bool:
    return caminho.suffix.lower() in EXTENSOES_VIDEO


def contar_em_imagem(modelo, imagem, conf, pasta_saida):
    """Detecta e conta gado numa unica foto. Retorna a contagem."""
    resultado = modelo.predict(source=str(imagem), conf=conf, verbose=False)[0]
    contagem = sum(1 for _ in caixas_gado(resultado))

    if pasta_saida is not None:
        pasta_saida.mkdir(parents=True, exist_ok=True)
        imagem_anotada = resultado.plot(boxes=False, labels=False, masks=False)
        for caixa in caixas_gado(resultado):
            x1, y1, x2, y2 = map(int, caixa.xyxy[0].tolist())
            # Mantem o desenho restrito as mesmas caixas usadas na contagem.
            import cv2

            cv2.rectangle(imagem_anotada, (x1, y1), (x2, y2), (0, 255, 0), 2)
        import cv2

        cv2.imwrite(str(pasta_saida / f"{imagem.stem}_anotada.jpg"), imagem_anotada)

    return contagem


def contar_em_video(modelo, video, conf, pasta_saida, tracker=TRACKER_PADRAO):
    """Rastreia o gado ao longo do video e conta IDs unicos.

    Retorna (qtd_unicos, pico_simultaneo):
      - qtd_unicos: numero de animais distintos vistos no video inteiro.
      - pico_simultaneo: maior numero de animais visiveis num mesmo quadro.
    """
    salvar = pasta_saida is not None
    if salvar:
        pasta_saida.mkdir(parents=True, exist_ok=True)

    # stream=True processa quadro a quadro sem estourar a memoria.
    # persist=True mantem os IDs de rastreamento entre os quadros.
    resultados = rastrear_video(
        modelo, video, conf, tracker,
        save=salvar,
        project=str(pasta_saida) if salvar else None,
        name="rastreado",
        exist_ok=True,
    )

    contagem = ContagemVideo()
    for resultado in resultados:
        contagem.atualizar(caixas_gado(resultado))

    return len(contagem.frames_por_id), contagem.pico


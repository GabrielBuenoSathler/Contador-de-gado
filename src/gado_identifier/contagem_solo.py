"""Registro do solo e contagem direcional em uma linha finita."""

from dataclasses import dataclass
import math


def coordenadas_linha(texto):
    try:
        ax, ay, bx, by = (float(valor) for valor in texto.split(","))
    except ValueError as erro:
        raise ValueError("Use x1,y1,x2,y2, com coordenadas entre 0 e 1.") from erro
    if not all(0 <= valor <= 1 for valor in (ax, ay, bx, by)) or (ax, ay) == (bx, by):
        raise ValueError("A linha precisa de dois pontos distintos entre 0 e 1.")
    return ax, ay, bx, by


class RegistroSolo:
    """Mapeia o quadro atual para o primeiro usando pontos do fundo."""

    def __init__(self):
        import cv2
        import numpy as np

        self.cv2, self.np = cv2, np
        self.ancora = None
        self.matriz_ancora = np.eye(3)
        self.quadros_ancora = 0
        self.falhas = 0

    def atualizar(self, quadro):
        cv2, np = self.cv2, self.np
        altura, largura = quadro.shape[:2]
        escala = min(1, 960 / largura)
        self.escala = escala
        pequeno = cv2.resize(quadro, (round(largura * escala), round(altura * escala)),
                             interpolation=cv2.INTER_AREA)
        cinza = cv2.cvtColor(pequeno, cv2.COLOR_BGR2GRAY)
        self.altura, self.largura = cinza.shape
        if self.ancora is None:
            self._fixar_ancora(cinza, self.matriz_ancora)
            return self.matriz_ancora

        if self.pontos is not None and len(self.pontos) >= 20:
            destino, achou, _ = cv2.calcOpticalFlowPyrLK(self.ancora, cinza, self.pontos, None)
            if destino is not None:
                volta, voltou, _ = cv2.calcOpticalFlowPyrLK(cinza, self.ancora, destino, None)
                if volta is not None:
                    erro = np.linalg.norm(self.pontos[:, 0] - volta[:, 0], axis=1)
                    validos = achou.ravel().astype(bool) & voltou.ravel().astype(bool) & (erro < 1.5)
                    if validos.sum() >= 20:
                        matriz, internos = cv2.findHomography(destino[validos], self.pontos[validos],
                                                              cv2.RANSAC, 2.5)
                        if (matriz is not None and np.isfinite(matriz).all()
                                and abs(matriz[2, 2]) > 1e-9 and abs(np.linalg.det(matriz)) > 1e-9
                                and internos.sum() >= max(20, validos.sum() * .5)):
                            atual = self.matriz_ancora @ matriz
                            if abs(atual[2, 2]) > 1e-9:
                                atual /= atual[2, 2]
                                self.quadros_ancora += 1
                                if self.quadros_ancora >= 3:
                                    self._fixar_ancora(cinza, atual)
                                return atual
        self.falhas += 1
        return None

    def _fixar_ancora(self, cinza, matriz):
        self.ancora = cinza
        self.matriz_ancora = matriz
        self.quadros_ancora = 0
        self.pontos = self.cv2.goodFeaturesToTrack(cinza, 800, .012, 12)


@dataclass(frozen=True)
class Cruzamento:
    segundo: float
    posicao: float
    id: int


class ContadorLinhaSolo:
    """Conta cruzamentos do lado positivo para o negativo da linha orientada."""

    def __init__(self, linha):
        ax, ay, bx, by = linha
        self.origem = ax, ay
        self.comprimento = math.hypot(bx - ax, by - ay)
        self.direcao = (bx - ax) / self.comprimento, (by - ay) / self.comprimento
        self.antes = {}
        self.ultimos = {}
        self.pendentes = {}
        self.armados = set()
        self.contados = set()
        self.cruzamentos = []

    def atualizar(self, segundo, pontos):
        dx, dy = self.direcao
        ax, ay = self.origem
        candidatos = []
        for identidade, x, y in pontos:
            if identidade is None:
                continue
            self.ultimos[identidade] = segundo
            if identidade in self.contados:
                continue
            distancia = dx * (y - ay) - dy * (x - ax)
            posicao = dx * (x - ax) + dy * (y - ay)
            anterior = self.antes.get(identidade)
            if anterior is not None and segundo - anterior[0] > .75:
                self.armados.discard(identidade)
                self.pendentes.pop(identidade, None)
            if distancia > 8:
                self.armados.add(identidade)
            if identidade in self.armados:
                if distancia > 0:
                    self.pendentes.pop(identidade, None)
                elif anterior is not None and anterior[1] > 0:
                    tempo, lado, alongamento = anterior
                    mix = lado / (lado - distancia)
                    self.pendentes[identidade] = Cruzamento(
                        float(tempo + mix * (segundo - tempo)),
                        float(alongamento + mix * (posicao - alongamento)), identidade)
                if distancia < -8:
                    evento = self.pendentes.pop(identidade, None)
                    self.armados.discard(identidade)
                    if evento is not None and 0 <= evento.posicao <= self.comprimento:
                        candidatos.append(evento)
            self.antes[identidade] = segundo, distancia, posicao

        # Tracks simultaneously near the gate can be two adjacent cattle, even
        # when their crossing times and positions are close.
        for evento in sorted(candidatos, key=lambda item: item.segundo):
            duplicado = any(
                abs(evento.segundo - antigo.segundo) <= .4
                and abs(evento.posicao - antigo.posicao) <= 34
                and segundo - self.ultimos[antigo.id] > .4
                for antigo in self.cruzamentos[-8:]
            )
            if not duplicado:
                self.cruzamentos.append(evento)
                self.contados.add(evento.id)

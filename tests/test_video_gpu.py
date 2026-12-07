"""Verifica o protocolo e as contagens do vídeo remoto sem GPU."""

import io
import queue
import struct
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from scripts.video_gpu_cliente import ler_exato, receber
from scripts.video_gpu_servidor import ContadorEvento, caixas_gado, medir_sobreposicoes


class TestVideoGPU(unittest.TestCase):
    def test_caixas_em_bloco_preservam_ids_ordem_e_sobreposicoes(self):
        dados = Mock()
        dados.tolist.return_value = [
            [0, 0, 10, 10, 7, 0.9, 19],
            [0, 0, 10, 10, 8, 0.7, 0],
            [1, 1, 9, 9, 9, 0.8, 19],
        ]
        caixas = caixas_gado(SimpleNamespace(data=dados), {0: "person", 19: "cow"})
        dados.tolist.assert_called_once_with()
        suspeitas, pares = medir_sobreposicoes(caixas, 0.5, 0.85)
        self.assertEqual(suspeitas, {0, 1})
        self.assertEqual(pares, [{
            "a": 0, "b": 1, "id_a": 7, "id_b": 9,
            "xyxy_a": [0, 0, 10, 10], "xyxy_b": [1, 1, 9, 9],
            "conf_a": 0.9, "conf_b": 0.8, "iou": 0.64, "ios": 1.0,
        }])
        contador = ContadorEvento(regiao=(0, 0, 1, 1))
        contador.atualizar(caixas, 10, 10)
        contador.atualizar(caixas, 10, 10)
        self.assertEqual(contador.total, 2)

    def test_caixas_sem_rastreamento_e_quadro_vazio(self):
        dados = Mock()
        dados.tolist.return_value = [[1, 2, 3, 4, 0.8, 0]]
        caixas = caixas_gado(SimpleNamespace(data=dados), {0: "cow"})
        self.assertEqual([caixa.id for caixa in caixas], [None])
        contador = ContadorEvento(regiao=(0, 0, 1, 1))
        contador.atualizar(caixas, 10, 10)
        self.assertEqual(contador.total, 0)

        dados.tolist.return_value = []
        self.assertEqual(caixas_gado(SimpleNamespace(data=dados), {0: "cow"}), [])

    def test_canal_truncado_e_reportado(self):
        with self.assertRaises(EOFError):
            ler_exato(io.BytesIO(b"ab"), 3)
        erros, fim = [], threading.Event()
        receber(io.BytesIO(struct.pack("!I", 4) + b"ab"), queue.Queue(1), erros, fim)
        self.assertTrue(fim.is_set())
        self.assertIn("completar um quadro", erros[0])

    def test_mantem_quadro_mais_recente_e_aceita_fim(self):
        canal = io.BytesIO(b"".join(struct.pack("!I", len(p)) + p for p in [b"abc", b"defg", b""]))
        quadros, erros, fim = queue.Queue(1), [], threading.Event()
        receber(canal, quadros, erros, fim)
        self.assertEqual(quadros.get_nowait(), b"defg")
        self.assertFalse(erros)
        self.assertTrue(fim.is_set())

    def test_rejeita_tamanho_excessivo_antes_de_ler_payload(self):
        erros, fim = [], threading.Event()
        receber(io.BytesIO(struct.pack("!I", 16 * 1024 * 1024 + 1)), queue.Queue(1), erros, fim)
        self.assertIn("16 MB", erros[0])
        self.assertTrue(fim.is_set())


if __name__ == "__main__":
    unittest.main()

"""Verifica o protocolo do video remoto sem SSH, GPU ou janela grafica."""

import io
import queue
import struct
import threading
import unittest

from scripts.video_gpu_cliente import ler_exato, receber


class TestVideoGPU(unittest.TestCase):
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

"""Filtragem de classes e coordenadas globais após a fusão dos recortes."""

import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch
import sys
import unittest

import numpy as np

from gado_identifier.deteccao_sahi import caixas_gado_sahi, DetectorSAHI
from scripts import video_sahi_servidor


def prediction(name, category_id, box, score=.8):
    return SimpleNamespace(category=SimpleNamespace(name=name, id=category_id),
        bbox=SimpleNamespace(to_xyxy=lambda: box), score=SimpleNamespace(value=score))


class TestSAHI(unittest.TestCase):
    def test_servidor_grava_quadros_incrementalmente_e_resume_trecho(self):
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        caixas = np.array([[0, 0, 10, 10, 0.9, 0], [1, 1, 9, 9, 0.8, 0]])
        detector = Mock(options={}, detectar=Mock(return_value=caixas))
        tracker = Mock(update=Mock(return_value=[
            [0, 0, 10, 10, 7, 0.9, 0, 0], [1, 1, 9, 9, 8, 0.8, 0, 1],
        ]))
        captura = Mock(isOpened=Mock(return_value=True), get=Mock(return_value=30))
        torch = SimpleNamespace(cuda=Mock(is_available=Mock(return_value=True)),
                                ones=MagicMock(), set_num_threads=Mock())
        modulos = {
            "cv2": SimpleNamespace(VideoCapture=Mock(return_value=captura), CAP_PROP_FPS=5),
            "torch": torch,
            "ultralytics.engine.results": SimpleNamespace(Boxes=Mock(), Results=Mock()),
            "ultralytics.trackers.bot_sort": SimpleNamespace(BOTSORT=Mock(return_value=tracker)),
        }
        with tempfile.TemporaryDirectory() as pasta:
            resumo = Path(pasta) / "teste.json"
            historico = Path(pasta) / "teste.quadros.jsonl"
            preset = Path(pasta) / "tracker.yaml"
            preset.write_text("tracker_type: botsort\ntrack_buffer: 300\ntrack_low_thresh: 0.1\n")
            args = ["sahi", "video.mp4", "--modelo", "gado.pt", "--tracker", str(preset),
                    "--sem-video", "--max-frames", "31", "--resumo", str(resumo)]

            def ler():
                for _ in range(30):
                    yield True, frame
                self.assertEqual(len(historico.read_text().splitlines()), 30)
                self.assertEqual(json.loads(resumo.read_text())["quadros"], 30)
                yield True, frame

            captura.read.side_effect = ler()
            with (patch.dict(sys.modules, modulos), patch.object(sys, "argv", args),
                  patch.object(sys, "stdout", io.TextIOWrapper(io.BytesIO())),
                  patch.object(sys, "stderr", io.StringIO()),
                  patch("gado_identifier.deteccao_sahi.DetectorSAHI", return_value=detector)):
                video_sahi_servidor.main()

            dados = json.loads(resumo.read_text())
            quadros = [json.loads(linha) for linha in historico.read_text().splitlines()]
            self.assertEqual(dados["registros_jsonl"], historico.name)
            self.assertNotIn("registros", dados)
            self.assertEqual(dados["quadros"], 31)
            self.assertFalse(dados["completo"])
            self.assertEqual(dados["pico"], 2)
            self.assertEqual(dados["ids_confirmados"], 2)
            self.assertEqual([r["quadro"] for r in quadros], list(range(1, 32)))
            self.assertTrue(all(r["agora"] == 2 and len(r["sobreposicoes"]) == 1 for r in quadros))
            self.assertAlmostEqual(
                dados["deteccao_ms_medio"], sum(r["deteccao_ms"] for r in quadros) / 31)
            captura.release.assert_called_once_with()
            self.assertEqual(detector.detectar.call_count, 32)

    def test_filtra_cow_coco19_e_remapeia_para_classe_zero(self):
        boxes = caixas_gado_sahi([prediction("person", 0, [1, 2, 8, 9]),
            prediction("cow", 19, [10, 20, 30, 40]),
            prediction("cow", 0, [40, 50, 60, 70])], (100, 200, 3))
        np.testing.assert_array_equal(boxes[:, :4], [[10, 20, 30, 40], [40, 50, 60, 70]])
        np.testing.assert_array_equal(boxes[:, 5], [0, 0])

    def test_vazios_invalidos_e_caixas_limitadas_ao_quadro(self):
        self.assertEqual(caixas_gado_sahi([], (100, 200, 3)).shape, (0, 6))
        boxes = caixas_gado_sahi([prediction("cow", 0, [-3, -2, 250, 110]),
            prediction("cow", 0, [30, 40, 10, 20]),
            prediction("cow", 0, [float("nan"), 0, 10, 20])], (100, 200, 3))
        self.assertEqual(len(boxes), 1)
        np.testing.assert_array_equal(boxes[0, :4], [0, 0, 200, 100])

    def test_rgb_resolucao_original_e_fusao_antes_da_saida(self):
        factory = Mock(return_value=SimpleNamespace(model=SimpleNamespace(names={19: "cow"})))
        sliced = Mock(return_value=SimpleNamespace(object_prediction_list=[]))
        modules = {"sahi": SimpleNamespace(AutoDetectionModel=SimpleNamespace(from_pretrained=factory)),
                   "sahi.predict": SimpleNamespace(get_sliced_prediction=sliced)}
        with patch.dict(sys.modules, modules):
            detector = DetectorSAHI("yolov8s.pt", slice_size=512, overlap=.2)
            frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
            frame[0, 0] = [10, 20, 30]
            detector.detectar(frame)
        rgb = sliced.call_args.args[0]
        self.assertEqual(rgb.shape, frame.shape)
        np.testing.assert_array_equal(rgb[0, 0], [30, 20, 10])
        self.assertEqual(sliced.call_args.kwargs["postprocess_type"], "GREEDYNMM")
        self.assertFalse(sliced.call_args.kwargs["postprocess_class_agnostic"])


if __name__ == "__main__":
    unittest.main()

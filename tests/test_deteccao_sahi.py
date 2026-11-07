"""Filtragem de classes e coordenadas globais após a fusão dos recortes."""

from types import SimpleNamespace
from unittest.mock import Mock, patch
import sys
import unittest

import numpy as np

from gado_identifier.deteccao_sahi import caixas_gado_sahi, DetectorSAHI


def prediction(name, category_id, box, score=.8):
    return SimpleNamespace(category=SimpleNamespace(name=name, id=category_id),
        bbox=SimpleNamespace(to_xyxy=lambda: box), score=SimpleNamespace(value=score))


class TestSAHI(unittest.TestCase):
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

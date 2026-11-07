import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from preparar_revisao import caixa_rotacao_inversa, suprimir_duplicadas
from reanotar_cows2021 import correspondencias


class TestReanotacao(unittest.TestCase):
    def test_rotated_boxes_return_to_original_coordinates(self):
        variants = {0: (10,20,40,50), 90: (30,10,60,40),
                    180: (60,30,90,60), 270: (20,60,50,90)}
        for angle, box in variants.items():
            self.assertEqual(caixa_rotacao_inversa(box, angle, 100, 80), (10,20,40,50))

    def test_rotation_nms_keeps_distinct_animals_and_best_duplicate(self):
        boxes = [dict(xyxy=[0,0,40,40], confidence=.9), dict(xyxy=[1,1,41,41], confidence=.6),
                 dict(xyxy=[50,0,90,40], confidence=.8)]
        self.assertEqual(suprimir_duplicadas(boxes), [boxes[0], boxes[2]])

    def test_single_prediction_cannot_cover_two_known_cows(self):
        torsos = [(0,0,20,20), (30,0,50,20)]
        self.assertEqual(len(correspondencias(torsos, [dict(xyxy=[0,0,50,30],confidence=.8)])), 1)
        boxes = [dict(xyxy=[0,0,25,25],confidence=.8), dict(xyxy=[25,0,55,25],confidence=.7)]
        self.assertEqual(correspondencias(torsos, boxes), [])
        self.assertEqual(correspondencias(torsos, []), [0,1])

    def test_containment_filter_removes_large_low_confidence_duplicate(self):
        cow = dict(xyxy=[0,100,300,200], confidence=.84)
        duplicate = dict(xyxy=[0,0,330,350], confidence=.38)
        second_cow = dict(xyxy=[400,0,650,100], confidence=.8)
        self.assertEqual(suprimir_duplicadas([cow,duplicate,second_cow], .85, "ios"), [cow,second_cow])


if __name__ == "__main__":
    unittest.main()

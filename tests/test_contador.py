"""Regressões de contagem sem GPU, pesos ou downloads."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from gado_identifier.caminhos import TRACKER_PADRAO, resolver_modelo
from gado_identifier.contador import ContagemVideo, contar_em_imagem, contar_em_video


def quadro(*caixas):
    return SimpleNamespace(
        names={0: "cow", 1: "person"},
        boxes=[SimpleNamespace(cls=classe, id=tid) for classe, tid in caixas],
    )


class TestContagem(unittest.TestCase):
    def test_video_filtra_classes_e_preserva_ids_entre_quadros(self):
        modelo = Mock()
        modelo.track.return_value = iter([
            quadro((0, 10), (0, 20), (1, 30)),
            quadro((0, 10), (0, None)),
            quadro((0, 40)),
        ])
        self.assertEqual(contar_em_video(modelo, Path("video.mp4"), 0.25, None), (3, 2))
        self.assertTrue(modelo.track.call_args.kwargs["stream"])

    def test_pico_inclui_deteccao_sem_id_e_limiar_filtra_ids_breves(self):
        contagem = ContagemVideo()
        contagem.atualizar(quadro((0, 10), (0, 20), (0, None)).boxes)
        contagem.atualizar(quadro((0, 10)).boxes)
        contagem.atualizar([])
        self.assertEqual(contagem.pico, 3)
        self.assertEqual(contagem.distintos(2), 1)
        self.assertEqual(contagem.distintos(), 2)

    def test_foto_conta_apenas_gado_e_salva_no_destino(self):
        resultado = Mock()
        resultado.names = {0: "cow", 1: "person"}
        resultado.boxes = quadro((0, None), (1, None), (0, None)).boxes
        import numpy as np
        resultado.plot.return_value = np.zeros((8, 8, 3), dtype="uint8")
        for caixa in resultado.boxes:
            caixa.xyxy = np.array([[1, 1, 4, 4]])
        modelo = Mock()
        modelo.predict.return_value = [resultado]
        with tempfile.TemporaryDirectory() as pasta:
            saida = Path(pasta) / "anotadas"
            with patch("cv2.rectangle") as rectangle, patch("cv2.imwrite", return_value=True) as write:
                self.assertEqual(contar_em_imagem(modelo, Path("foto.png"), 0.25, saida), 2)
            resultado.plot.assert_called_once_with(boxes=False, labels=False, masks=False)
            self.assertEqual(rectangle.call_count, 2)
            write.assert_called_once()
            self.assertTrue(saida.is_dir())

    def test_id_repetido_no_mesmo_quadro_nao_confirma_animal(self):
        contagem = ContagemVideo()
        contagem.atualizar(quadro((0, 10), (0, 10)).boxes)
        self.assertEqual(contagem.distintos(2), 0)
        contagem.atualizar([])
        contagem.atualizar(quadro((0, 10)).boxes)
        self.assertEqual(contagem.distintos(2), 1)

    def test_recursos_movidos_e_modelo_explicito(self):
        self.assertTrue(Path(TRACKER_PADRAO).is_file())
        with tempfile.TemporaryDirectory() as pasta:
            raiz = Path(pasta)
            (raiz / "modelos").mkdir()
            peso = raiz / "modelos" / "modelo.pt"
            peso.touch()
            with patch("gado_identifier.caminhos.RAIZ_PROJETO", raiz):
                self.assertEqual(resolver_modelo("modelo.pt"), str(peso))
                self.assertEqual(resolver_modelo(str(peso)), str(peso))
                self.assertEqual(resolver_modelo("outro.pt"), "outro.pt")


if __name__ == "__main__":
    unittest.main()

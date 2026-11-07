"""Associação entre a saída BoT-SORT e as caixas originais do RF-DETR."""

import unittest
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

from gado_identifier.contador import ContagemVideo
from gado_identifier.rastreamento_rfdetr import (
    associar_ids, RastreamentoRFDETR, configurar_reid, EncoderAuditado,
)


class TestRastreamentoRFDETR(unittest.TestCase):
    def test_reid_externo_resolve_caminho_relativo_ao_preset(self):
        options = dict(with_reid=True, model="../modelos/encoder.pt")
        result = configurar_reid(options, Path("/tmp/projeto/configs/reid.yaml"))
        self.assertEqual(result["model"], "/tmp/projeto/modelos/encoder.pt")
        self.assertEqual(options["model"], "../modelos/encoder.pt")

    def test_model_auto_incompativel_com_rf_detr_e_sem_encoder(self):
        with self.assertRaisesRegex(ValueError, "modelo externo"):
            configurar_reid(dict(with_reid=True, model="auto"), Path("preset.yaml"))
        result = configurar_reid(dict(with_reid=True, model="auto"), Path("preset.yaml"), reid=False)
        self.assertFalse(result["with_reid"])

    def test_cli_encoder_ativa_reid_e_nao_aceita_contradicao(self):
        result = configurar_reid(dict(with_reid=False, model="auto"), Path("preset.yaml"),
                                 reid_model="/tmp/encoder.pt", appearance_thresh=.85)
        self.assertTrue(result["with_reid"])
        self.assertEqual(result["appearance_thresh"], .85)
        with self.assertRaisesRegex(ValueError, "não pode"):
            configurar_reid({}, Path("preset.yaml"), reid=False, reid_model="encoder.pt")

    def test_auditoria_preserva_features_e_registra_embeddings_gerados(self):
        features = [[1., 2., 3.], None]
        encoder = EncoderAuditado(Mock(return_value=features))
        result = encoder("image", ["box1", "box2"])
        self.assertIs(result, features)
        self.assertEqual(encoder.stats["recortes"], 2)
        self.assertEqual(encoder.stats["embeddings_validos"], 1)
        self.assertEqual(encoder.stats["dimensao"], 3)
        with self.assertRaisesRegex(ValueError, "divergente"):
            encoder("image", ["box1"])

    def test_preset_conservador_preserva_buffer_em_segundos_e_aplica_override(self):
        factory = Mock()
        config = Path(__file__).resolve().parents[1] / "configs/botsort_rfdetr_estavel.yaml"
        with patch.dict(sys.modules, {"ultralytics.trackers.bot_sort": SimpleNamespace(BOTSORT=factory)}):
            rastreio = RastreamentoRFDETR(config, fps=50, new_track_thresh=.7)
        self.assertEqual(factory.call_args.args[0].track_buffer, 500)
        self.assertEqual(factory.call_args.args[0].new_track_thresh, .7)
        self.assertEqual(rastreio.min_frames, 15)
        self.assertFalse(rastreio.options["with_reid"])

    def test_nao_confirma_id_antes_de_15_observacoes_e_nao_conta_reaparecimento_duas_vezes(self):
        contagem = ContagemVideo()
        caixas = [([0, 0, 10, 10], .8)]
        tracks = [[0, 0, 10, 10, 11, .8, 0, 0]]
        for _ in range(14):
            contagem.atualizar(associar_ids(caixas, tracks, .25))
        self.assertEqual(contagem.distintos(15), 0)
        contagem.atualizar([])
        contagem.atualizar(associar_ids(caixas, tracks, .25))
        self.assertEqual(contagem.distintos(15), 1)
        contagem.atualizar(associar_ids(caixas, tracks, .25))
        self.assertEqual(contagem.distintos(15), 1)

    def test_preserva_indices_com_saida_reordenada_e_caixa_sem_track(self):
        caixas = [([0, 0, 10, 10], .8), ([20, 0, 30, 10], .9), ([40, 0, 50, 10], .7)]
        tracks = [[20, 0, 30, 10, 22, .9, 0, 1], [0, 0, 10, 10, 11, .8, 0, 0]]
        result = associar_ids(caixas, tracks, .25)
        self.assertEqual([b.id for b in result], [11, 22, None])

    def test_caixa_fraca_nao_desloca_id_e_id_negativo_nao_conta(self):
        caixas = [([0, 0, 10, 10], .1), ([20, 0, 30, 10], .8)]
        tracks = [[20, 0, 30, 10, 22, .8, 0, 1], [0, 0, 10, 10, -1, .1, 0, 0]]
        result = associar_ids(caixas, tracks, .25)
        self.assertEqual([b.id for b in result], [22])

    def test_mesmo_id_reaparece_e_conta_apenas_uma_vez(self):
        contagem = ContagemVideo()
        caixas = [([0, 0, 10, 10], .8)]
        tracks = [[0, 0, 10, 10, 11, .8, 0, 0]]
        for _ in range(3):
            contagem.atualizar(associar_ids(caixas, tracks, .25))
        contagem.atualizar([])
        for _ in range(3):
            contagem.atualizar(associar_ids(caixas, tracks, .25))
        self.assertEqual(contagem.distintos(5), 1)


if __name__ == "__main__":
    unittest.main()

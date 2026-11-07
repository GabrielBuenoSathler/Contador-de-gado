"""Auditoria do dataset e preservação da avaliação reservada do RF-DETR."""

from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("treinar_rfdetr", ROOT / "scripts/treinar_rfdetr.py")
rfdetr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rfdetr)
with patch.dict("sys.modules", {"treinar_rfdetr": rfdetr}):
    compare_spec = importlib.util.spec_from_file_location("comparar", ROOT / "scripts/comparar_rfdetr_yolo.py")
    compare = importlib.util.module_from_spec(compare_spec)
    compare_spec.loader.exec_module(compare)


class TestRFDETR(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data.yaml"
        self.data.write_text("train: images/train\nval: images/val\ntest: images/test\nnames: {0: cow}\n")
        self.records = []
        for split in ("train", "val", "test"):
            (self.root / "images" / split).mkdir(parents=True)
            (self.root / "labels" / split).mkdir(parents=True)
            (self.root / "images" / split / "cow.jpg").write_bytes(split.encode())
            (self.root / "labels" / split / "cow.txt").write_text("0 0.5 0.5 0.2 0.3\n")
            self.records.append(dict(stem="cow", group=split, split=split, boxes=1))
        self.manifest()

    def manifest(self):
        (self.root / "manifesto.json").write_text(json.dumps(dict(records=self.records)))

    def test_dry_run_audita_sem_importar_modelo_e_reserva_teste(self):
        out = self.root / "run"
        stream = io.StringIO()
        with redirect_stdout(stream):
            self.assertEqual(rfdetr.main([str(self.data), "--dry-run", "--output", str(out)]), 0)
        result = json.loads(stream.getvalue())
        self.assertFalse(result["options"]["run_test"])
        self.assertEqual(result["audit"]["splits"]["train"]["boxes"], 1)
        self.assertFalse(out.exists())

    def test_rejeita_grupo_entre_splits(self):
        self.records[1]["group"] = "train"
        self.manifest()
        with self.assertRaisesRegex(ValueError, "mais de um split"):
            rfdetr.auditar_dataset(self.data)

    def test_rejeita_imagem_identica_entre_splits(self):
        (self.root / "images/val/cow.jpg").write_bytes(b"train")
        with self.assertRaisesRegex(ValueError, "idêntica"):
            rfdetr.auditar_dataset(self.data)

    def test_rejeita_label_ausente_e_caixa_nan(self):
        label = self.root / "labels/train/cow.txt"
        label.unlink()
        with self.assertRaises(FileNotFoundError):
            rfdetr.auditar_dataset(self.data)
        label.write_text("0 nan 0.5 0.2 0.3\n")
        with self.assertRaisesRegex(ValueError, "Caixa inválida"):
            rfdetr.auditar_dataset(self.data)

    def test_rejeita_rascunhos_e_aceita_negativo_explicito(self):
        self.records[0].update(reviewed=False)
        self.manifest()
        with self.assertRaisesRegex(ValueError, "não revisada"):
            rfdetr.auditar_dataset(self.data)
        self.records[0].update(reviewed=True, reviewed_by="reviewer", boxes=0)
        self.manifest()
        (self.root / "labels/train/cow.txt").write_text("")
        self.assertEqual(rfdetr.auditar_dataset(self.data)["splits"]["train"]["negatives"], 1)

    def test_contagem_inclui_negativos_e_matching_nao_reutiliza_objeto(self):
        truth = {1: [[0, 0, 10, 10]], 2: []}
        predictions = {1: [dict(xyxy=[0, 0, 10, 10], score=0.9),
                           dict(xyxy=[0, 0, 10, 10], score=0.8)],
                       2: [dict(xyxy=[0, 0, 5, 5], score=0.7)]}
        metrics = compare.metricas_limiar(truth, predictions, 0.25)
        self.assertEqual((metrics["tp"], metrics["fp"], metrics["fn"]), (1, 2, 0))
        self.assertEqual(metrics["count_mae"], 1)
        self.assertEqual(metrics["count_bias"], 1)
        self.assertEqual(metrics["peak_count_error"], 1)

    def test_limiar_pode_remover_todas_predicoes(self):
        metrics = compare.metricas_limiar({1: [[0, 0, 10, 10]]}, {1: []}, 0.25)
        self.assertEqual((metrics["precision"], metrics["recall"]), (0, 0))
        self.assertEqual(metrics["count_bias"], -1)


if __name__ == "__main__":
    unittest.main()

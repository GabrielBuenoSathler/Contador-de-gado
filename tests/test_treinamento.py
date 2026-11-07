"""Configuração de treino sem GPU, pesos ou execução de treinamento."""

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("treinar", ROOT / "scripts" / "treinar.py")
treinar = importlib.util.module_from_spec(spec)
spec.loader.exec_module(treinar)


class TestConfiguracaoTreino(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "dados/dataset/cattle_yolo/data.yaml"
        self.data.parent.mkdir(parents=True)
        self.data.write_text("names: [cow]\n")
        self.config = ROOT / "configs/treino_gpu.yaml"
        self.root_patch = patch.object(treinar, "RAIZ_PROJETO", self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)

    def dry_run(self, *extra):
        output = io.StringIO()
        with redirect_stdout(output), patch.object(treinar, "carregar_modelo") as load:
            self.assertEqual(treinar.main(["--config", str(self.config), "--dry-run", *extra]), 0)
            load.assert_not_called()
        return json.loads(output.getvalue())

    def test_preset_resolve_caminhos_e_ativa_cuda_amp(self):
        result = self.dry_run()
        self.assertEqual(result["data"], str(self.data))
        self.assertEqual(result["model"], str(self.root / "modelos/yolov8n.pt"))
        self.assertEqual(result["device"], "0")
        self.assertTrue(result["amp"])
        self.assertEqual(result["freeze"], 0)

    def test_cli_sobrescreve_preset_inclusive_dataset_e_amp(self):
        other = self.root / "outro.yaml"
        other.touch()
        result = self.dry_run(str(other), "--epochs", "7", "--batch", "2",
                              "--device", "cpu", "--no-amp")
        self.assertEqual(result["data"], str(other))
        self.assertEqual(result["epochs"], 7)
        self.assertEqual(result["batch"], 2)
        self.assertEqual(result["device"], "cpu")
        self.assertFalse(result["amp"])

    def test_gpu_indisponivel_falha_antes_de_carregar_modelo(self):
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        error = io.StringIO()
        with patch.dict(sys.modules, {"torch": torch}), redirect_stderr(error):
            with patch.object(treinar, "carregar_modelo") as load:
                with self.assertRaises(SystemExit) as exc:
                    treinar.main(["--config", str(self.config)])
                self.assertEqual(exc.exception.code, 2)
                load.assert_not_called()
        self.assertIn("GPU CUDA solicitada, mas indisponível", error.getvalue())

    def test_comando_cpu_anterior_continua_funcionando(self):
        torch = SimpleNamespace(set_num_threads=Mock())
        model = Mock()
        with patch.dict(sys.modules, {"torch": torch}):
            with patch.object(treinar, "carregar_modelo", return_value=model):
                self.assertEqual(treinar.main([str(self.data), "--device", "cpu"]), 0)
        self.assertEqual(model.train.call_args.kwargs["device"], "cpu")
        self.assertFalse(model.train.call_args.kwargs["amp"])

    def test_scratch_nao_carrega_pesos_pre_treinados(self):
        torch = SimpleNamespace(set_num_threads=Mock())
        model = Mock()
        with patch.dict(sys.modules, {"torch": torch}):
            with patch.object(treinar, "carregar_modelo", return_value=model) as load:
                treinar.main([str(self.data), "--device", "cpu", "--modelo", "yolov8l.yaml",
                              "--from-scratch", "--project", str(self.root / "novos")])
        load.assert_called_once_with("yolov8l.yaml")
        options = model.train.call_args.kwargs
        self.assertIs(options["pretrained"], False)
        self.assertIs(options["resume"], False)
        self.assertEqual(options["project"], str(self.root / "novos"))

    def test_scratch_rejeita_checkpoint_e_camadas_congeladas(self):
        for extra in (["--modelo", "best.pt"],
                      ["--modelo", "yolov8l.yaml", "--freeze", "10"]):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()):
                with patch.object(treinar, "carregar_modelo") as load:
                    with self.assertRaises(SystemExit):
                        treinar.main([str(self.data), "--from-scratch", *extra])
                    load.assert_not_called()


if __name__ == "__main__":
    unittest.main()

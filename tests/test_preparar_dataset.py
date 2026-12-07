"""Validacao de dados antes de exportar um dataset YOLO."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "preparar_dataset", ROOT / "scripts" / "preparar_dataset.py"
)
preparar_dataset = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preparar_dataset)


class TestValidacaoDataset(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.archive = self.root / "mini.zip"

    def criar_zip(self, grupos, anotacao=""):
        with ZipFile(self.archive, "w") as arquivo:
            for i, grupo in enumerate(grupos):
                stem = f"DJI_2024010{grupo}0000_{i:04d}_V"
                base = f"Cattle_drone_images/Fazenda/JPGImages/DJI_2024010{grupo}0000"
                arquivo.writestr(f"{base}/{stem}.JPG", b"imagem")
                arquivo.writestr(
                    f"Cattle_drone_images/Fazenda/YOLO_1.1/DJI_2024010{grupo}0000/obj_train_data/{stem}.txt",
                    anotacao,
                )

    def executar(self, destino):
        with patch("sys.argv", ["preparar_dataset.py", str(self.archive), "--destino", str(destino)]):
            preparar_dataset.main()

    def test_rejeita_menos_de_cinco_grupos_antes_de_criar_destino(self):
        self.criar_zip([1, 2, 3, 4], "0 0.5 0.5 0.2 0.2")
        destino = self.root / "export"
        with self.assertRaisesRegex(ValueError, "pelo menos 5 grupos"):
            self.executar(destino)
        self.assertFalse(destino.exists())

    def test_rejeita_dataset_sem_caixas_positivas_antes_de_criar_destino(self):
        self.criar_zip([1, 2, 3, 4, 5])
        destino = self.root / "export"
        with self.assertRaisesRegex(ValueError, "não contém caixas positivas"):
            self.executar(destino)
        self.assertFalse(destino.exists())


if __name__ == "__main__":
    unittest.main()

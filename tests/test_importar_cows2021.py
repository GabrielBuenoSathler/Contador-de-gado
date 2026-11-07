"""Checks for rotated annotation conversion and source split preservation."""
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest

from PIL import Image

spec = importlib.util.spec_from_file_location(
    "importar_cows2021", Path(__file__).parents[1] / "scripts/importar_cows2021.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_rotated_box_encloses_rotated_corners():
    box = module.rotated_to_yolo(50, 50, 40, 20, math.pi / 4, 100, 100)
    assert all(math.isclose(a, b) for a, b in zip(box, (0.5, 0.5, 0.6/math.sqrt(2), 0.6/math.sqrt(2))))


def test_rotated_box_clips_at_image_edge():
    assert module.rotated_to_yolo(0, 50, 40, 20, 0, 100, 100) == (0.1, 0.5, 0.2, 0.2)
    for cx in (float("nan"), -100):
        try:
            module.rotated_to_yolo(cx, 50, 40, 20, 0, 100, 100)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid box accepted")


def test_import_preserves_splits_excludes_heads_and_deduplicates(tmp_path, use_xml=True):
    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "download_complete.json").write_text("{}")
    for index, (split, (part, folder)) in enumerate(module.SPLITS.items()):
        image_dir = sources / "Detection_and_localisation" / part / "images" / folder
        image_dir.mkdir(parents=True)
        # train/test deliberately contain byte-identical images.
        image = image_dir / f"{index:05d}.jpg"
        Image.new("RGB", (100, 100), "white" if split != "val" else "black").save(image)
        image.with_suffix(".xml").write_text(
            '<annotation><folder>block_001</folder><filename>frame_2020-02-05</filename>'
            '<size><width>100</width><height>100</height></size>'
            '<object><name>head</name><bndbox/></object>'
            '<object><name>cow</name><robndbox><cx>50</cx><cy>50</cy>'
            '<w>40</w><h>20</h><angle>0</angle></robndbox></object></annotation>')
        annotations = sources / "Detection_and_localisation" / part / "annotations"
        annotations.mkdir(exist_ok=True)
        (annotations / f"instances_{folder}.json").write_text(json.dumps({
            "categories": [{"id": 1, "supercategory": "cow", "name": "xin"}],
            "images": [{"id": index, "file_name": image.name, "width": 100, "height": 100}],
            "annotations": [{"image_id": index, "category_id": 1, "bbox": [30, 40, 40, 20, 0]}]}))
        if not use_xml:
            image.with_suffix(".xml").unlink()
    manifest = module.import_dataset(tmp_path)
    assert manifest["summary"]["train"]["images"] == 0
    assert manifest["summary"]["val"] == {"images": 1, "boxes": 1}
    assert manifest["summary"]["test"] == {"images": 1, "boxes": 1}
    assert len(manifest["excluded_exact_duplicates"]) == 1
    assert manifest["skipped_non_cow_points"] == (3 if use_xml else 0)
    assert manifest["training_ready"] is False
    assert all(r["reviewed"] is False for r in manifest["records"])
    assert (sources / "Detection_and_localisation/Train/images/train/00000.jpg").exists()
    label = (tmp_path / "labels/test/cows2021_00002.txt").read_text().split()
    assert label == ["0", "0.5000000000", "0.5000000000", "0.4000000000", "0.2000000000"]
    return manifest


class TestImportCows2021(unittest.TestCase):
    def test_rotated_corners(self):
        test_rotated_box_encloses_rotated_corners()

    def test_edge_clipping(self):
        test_rotated_box_clips_at_image_edge()

    def test_source_import(self):
        with tempfile.TemporaryDirectory() as root:
            test_import_preserves_splits_excludes_heads_and_deduplicates(Path(root))

    def test_official_coco_without_xml(self):
        with tempfile.TemporaryDirectory() as root:
            manifest = test_import_preserves_splits_excludes_heads_and_deduplicates(Path(root), use_xml=False)
            self.assertTrue(all(r["annotation_origin"] == "official_rotated_coco_to_axis_aligned_yolo"
                                for r in manifest["records"]))

    def test_combine_preserves_base_and_isolates_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "cows"
            source.mkdir()
            test_import_preserves_splits_excludes_heads_and_deduplicates(source)
            base = root / "base"
            for split in module.SPLITS:
                (base / "images" / split).mkdir(parents=True)
                (base / "labels" / split).mkdir(parents=True)
                Image.new("RGB", (50, 50), "red").save(base / "images" / split / (split + ".jpg"))
                (base / "labels" / split / (split + ".txt")).write_text("\n" if split == "val" else "0 0.5 0.5 0.4 0.2\n")
            (base / "manifesto.json").write_text("{}")
            output = root / "combined"
            module.combine(base, source, output)
            manifest = json.loads((output / "manifesto.json").read_text())
            self.assertEqual(manifest["base_images_preserved"], 3)
            self.assertEqual(len(manifest["records"]), 5)
            self.assertEqual(manifest["summary"]["val"]["boxes"], 1)
            self.assertFalse(manifest["training_ready"])
            for split in module.SPLITS:
                image = Path("images") / split / (split + ".jpg")
                label = Path("labels") / split / (split + ".txt")
                self.assertEqual((base / image).read_bytes(), (output / image).read_bytes())
                self.assertEqual((base / label).read_bytes(), (output / label).read_bytes())
            (output / "labels/train/train.txt").write_text("corrected independently\n")
            self.assertEqual((base / "labels/train/train.txt").read_text(), "0 0.5 0.5 0.4 0.2\n")


if __name__ == "__main__":
    unittest.main()

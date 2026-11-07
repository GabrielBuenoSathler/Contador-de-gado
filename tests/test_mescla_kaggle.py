"""Conversão de coordenadas, preservação dos splits e bloqueio de treino pendente."""
import csv
from contextlib import redirect_stderr
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from unittest.mock import Mock
from types import SimpleNamespace
from zipfile import ZipFile

from PIL import Image
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from mesclar_dataset_kaggle import converter_caixa, mesclar, GROUP
import treinar


class TestMesclaKaggle(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.base=self.root/"base"
        records=[]
        for i,split in enumerate(("train","val","test")):
            (self.base/"images"/split).mkdir(parents=True)
            (self.base/"labels"/split).mkdir(parents=True)
            Image.new("RGB",(24,16),(i*90,30,50)).save(self.base/"images"/split/(split+".jpg"))
            (self.base/"labels"/split/(split+".txt")).write_text("0 0.5 0.5 0.25 0.25\n")
            records.append(dict(stem=split,group=split,split=split,boxes=1,source="original"))
        (self.base/"manifesto.json").write_text(json.dumps(dict(records=records,
            groups={s:s for s in ("train","val","test")},source="existing_annotations")))
        (self.base/"data.yaml").write_text(yaml.safe_dump(dict(path=str(self.base),
            train="images/train",val="images/val",test="images/test",names={0:"cow"})))
        self.archive=self.root/"source.zip"
        image=io.BytesIO()
        Image.new("RGB",(32,20),"green").save(image,format="JPEG")
        rows="ID,Class,Confidence,ymin,xmin,ymax,xmax\nID_a,cattle,0.0,0.1,0.2,0.5,0.8\nID_a,cattle,0.0,0.2,0.2,0.2,0.4\n"
        with ZipFile(self.archive,"w") as z:
            z.writestr("Train.csv",rows)
            z.writestr("train_images/train_images/ID_a.jpg",image.getvalue())
            z.writestr("test_images/test_images/ID_test.jpg",image.getvalue())
        self.output=self.root/"merged"

    def test_conversion_xyxy_and_zero_area(self):
        row=dict(Class="cattle",xmin="0.2",ymin="0.1",xmax="0.8",ymax="0.5")
        for actual,expected in zip(converter_caixa(row),(.5,.3,.6,.4)):
            self.assertAlmostEqual(actual,expected)
        self.assertIsNone(converter_caixa({**row,"xmax":"0.2"}))
        with self.assertRaises(ValueError):
            converter_caixa({**row,"xmin":"nan"})

    def test_merge_preserves_evaluation_and_does_not_invent_review(self):
        report=mesclar(self.base/"data.yaml",self.archive,self.output)
        self.assertEqual(report["added_images"],1)
        self.assertEqual(report["added_boxes"],1)
        self.assertEqual(len(report["excluded_zero_area_rows"]),1)
        self.assertEqual(report["excluded_unlabeled_kaggle_test_images"],1)
        for split in ("val","test"):
            for kind,ext in (("images","jpg"),("labels","txt")):
                path=Path(kind)/split/f"{split}.{ext}"
                self.assertEqual((self.base/path).read_bytes(),(self.output/path).read_bytes())
        label=(self.output/"labels/train/kaggle_v1_ID_a.txt").read_text().split()
        self.assertEqual(label[0],"0")
        self.assertEqual(list(map(float,label[1:])),[.5,.3,.6,.4])
        manifest=json.loads((self.output/"manifesto.json").read_text())
        self.assertIs(manifest["training_ready"],False)
        record=manifest["records"][-1]
        self.assertEqual((record["group"],record["split"]),(GROUP,"train"))
        self.assertIs(record["reviewed"],False)
        self.assertIsNone(record["reviewed_by"])
        self.assertFalse((self.output/"images/test/ID_test.jpg").exists())
        with self.assertRaises(ValueError):
            mesclar(self.base/"data.yaml",self.archive,self.output)

    def test_exact_duplicate_of_base_is_excluded(self):
        with ZipFile(self.archive,"a") as z:
            z.writestr("train_images/train_images/ID_dup.jpg",(self.base/"images/train/train.jpg").read_bytes())
        # Rewrite CSV in a new archive, without introducing duplicate ZIP member names.
        revised=self.root/"revised.zip"
        with ZipFile(self.archive) as source, ZipFile(revised,"w") as dest:
            for name in source.namelist():
                content=source.read(name)
                if name=="Train.csv":
                    content+=b"ID_dup,cattle,0.0,0.1,0.2,0.5,0.8\n"
                dest.writestr(name,content)
        report=mesclar(self.base/"data.yaml",revised,self.output)
        self.assertEqual(report["added_images"],1)
        self.assertEqual(len(report["excluded_exact_duplicates"]),1)

    def test_pending_merge_refuses_training_before_loading_model(self):
        mesclar(self.base/"data.yaml",self.archive,self.output)
        with patch.object(treinar,"carregar_modelo") as load, redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                treinar.main([str(self.output/"data.yaml"),"--device","cpu"])
            self.assertEqual(caught.exception.code,2)
            load.assert_not_called()

    def test_explicit_draft_use_preserves_unreviewed_metadata(self):
        mesclar(self.base/"data.yaml",self.archive,self.output)
        before=(self.output/"manifesto.json").read_bytes()
        model=Mock()
        torch=SimpleNamespace(set_num_threads=Mock())
        with patch.dict(sys.modules,{"torch":torch}), patch.object(treinar,"carregar_modelo",return_value=model):
            treinar.main([str(self.output/"data.yaml"),"--device","cpu","--accept-dataset-draft"])
        model.train.assert_called_once()
        self.assertEqual((self.output/"manifesto.json").read_bytes(),before)
        callback=next(c.args[1] for c in model.add_callback.call_args_list if c.args[0]=="on_train_start")
        saved=self.root/"run"
        saved.mkdir()
        callback(SimpleNamespace(save_dir=saved))
        evidence=json.loads((saved/"dataset_use.json").read_text())
        self.assertIs(evidence["human_review_claimed"],False)
        self.assertEqual(evidence["pending_review_images"],1)


if __name__=="__main__":
    unittest.main()

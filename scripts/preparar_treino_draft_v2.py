#!/usr/bin/env python3
"""Build an explicitly experimental YOLO dataset from the v2 review drafts."""
import argparse, json, shutil
from pathlib import Path

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--source',type=Path,default=Path('dados/dataset/revisao_drone_v2_20261206_050849')); ap.add_argument('--dest',type=Path,required=True); a=ap.parse_args()
    src=a.source.resolve(); dst=a.dest.resolve()
    if dst.exists(): raise SystemExit(f'destination already exists: {dst}')
    records=[]
    for group,split in [('voo_02','train'),('voo_01','val')]:
        for image in sorted((src/'images'/group).glob('*.jpg')):
            stem=image.stem; label=src/'draft_labels'/group/(stem+'.txt')
            if not label.is_file(): raise SystemExit(f'missing draft label: {label}')
            (dst/'images'/split).mkdir(parents=True,exist_ok=True); (dst/'labels'/split).mkdir(parents=True,exist_ok=True)
            shutil.copy2(image,dst/'images'/split/image.name); shutil.copy2(label,dst/'labels'/split/(stem+'.txt'))
            records.append({'image':f'images/{split}/{image.name}','label':f'labels/{split}/{stem}.txt','group':group,'split':split,'reviewed':False,'reviewed_by':None})
    (dst/'data.yaml').write_text('path: .\ntrain: images/train\nval: images/val\nnames:\n  0: cow\n')
    (dst/'manifesto.json').write_text(json.dumps({'status':'experimental_draft_pending_review','training_ready':False,'training_blockers':['human_annotation_review_required'],'source':str(src),'records':records},indent=2)+'\n')
    print(json.dumps({'destination':str(dst),'train':sum(r['split']=='train' for r in records),'val':sum(r['split']=='val' for r in records),'boxes':sum(len((dst/r['label']).read_text().splitlines()) for r in records)},indent=2))
if __name__=='__main__': main()

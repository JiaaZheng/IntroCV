"""Verify official archive; preserve official test split; reserve normal calibration."""
from pathlib import Path
import csv
import hashlib
import json
import tarfile
import numpy as np
from .common import ROOT, SSD, CATEGORIES, dump, storage_path

HASH='2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362'

def main():
    archive=SSD/'datasets/VisA_20220922.tar'
    h=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest()
    if h != HASH: raise ValueError(f'Archive checksum mismatch: {h}')
    raw=SSD/'datasets/VisA_raw'; raw.mkdir(exist_ok=True)
    if not (raw/'.extracted').exists():
        with tarfile.open(archive) as t: t.extractall(raw,filter='data')
        (raw/'.extracted').touch()
    split=ROOT/'vendor/spot-diff/split_csv/1cls.csv'
    with split.open() as f: rows=list(csv.DictReader(f))
    summaries=[]
    prepared=SSD/'datasets/VisA_pytorch/1cls'
    for cat in CATEGORIES:
        cr=[r for r in rows if r['object']==cat]
        train=[r for r in cr if r['split']=='train']
        rng=np.random.default_rng(3407)
        train=[train[i] for i in rng.permutation(len(train))]
        calibration=train[-64:]; pool=train[:-64]
        def record(r):
            return {'id':r['image'],'path':str((raw/r['image']).relative_to(SSD)),
                    'mask':str((raw/r['mask']).relative_to(SSD)) if r.get('mask') else None,
                    'label':int(r['label']!='normal'),'category':cat}
        refs=[record(r) for r in pool]
        cal=[record(r) for r in calibration]
        test=[record(r) for r in cr if r['split']=='test']
        for i,r in enumerate(refs):
            dest=prepared/cat/'train/good'/f'{i:05d}__{Path(r["path"]).name}'
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists(): dest.symlink_to(storage_path(r['path']))
        for r in test:
            sub='bad' if r['label'] else 'good'
            dest=prepared/cat/'test'/sub/Path(r['path']).name
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists(): dest.symlink_to(storage_path(r['path']))
            if r['mask']:
                md=prepared/cat/'ground_truth/bad'/Path(r['mask']).name
                md.parent.mkdir(parents=True,exist_ok=True)
                if not md.exists(): md.symlink_to(storage_path(r['mask']))
        ids=[r['id'] for r in refs+cal+test]
        assert len(ids)==len(set(ids))
        value={'category':cat,'reference_pool':refs,'calibration':cal,'test':test,
               'sampling':'fixed random training permutation seed 3407; seed s, k shots = [s*k:(s+1)*k]',
               'archive_sha256':h,'official_split':'spot-diff/split_csv/1cls.csv'}
        dump(ROOT/'configs/manifests'/f'{cat}.json',value)
        summaries.append({'category':cat,'reference_pool':len(refs),'calibration':len(cal),
                          'test_normal':sum(r['label']==0 for r in test),'test_anomaly':sum(r['label']==1 for r in test)})
    dump(ROOT/'configs/data_audit.json',{'archive_sha256':h,'categories':summaries,'input_size':448,'evaluation_size':256})
    print(json.dumps(summaries,indent=2))

if __name__=='__main__': main()

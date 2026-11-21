"""Fail closed on missing experiments, mixed data identities or invalid metrics."""
import json
import numpy as np
from .common import ROOT,SSD,CATEGORIES,MANDATORY,manifest,mask,dump

def main():
    expected=[]
    for cat in CATEGORIES:
        for shot in [1,2,4,8]:
            for seed in range(3): expected.append(('dino_last','clean',cat,shot,seed))
        for method in ['template','autoencoder','dino_random25','dino_coreset','dino_multi','dino_nomask','dino_norotation','dino_clip_fusion']:
            for seed in range(3): expected.append((method,'clean',cat,8,seed))
        expected.append(('anomalyclip','clean',cat,0,0))
        if cat in MANDATORY:
            for condition in ['dark','blur']: expected.append(('dino_last',condition,cat,8,0))
    errors=[]; counts={}; tiny=[]
    for method,condition,cat,shot,seed in expected:
        directory=SSD/'runs'/method/condition/cat/f'{shot}shot_seed{seed}'
        try:
            metrics=json.loads((directory/'metrics.json').read_text()); records=json.loads((directory/'predictions.json').read_text())
            p=np.load(directory/'predictions.npz'); m=manifest(cat)
            assert [r['id'] for r in records]==[r['id'] for r in m['test']]
            assert [r['label'] for r in records]==[r['label'] for r in m['test']]
            assert metrics['calibration_n']==64 and metrics['test_n']==len(m['test'])
            assert len(p['calibration_scores'])==64
            assert p['maps'].shape==(len(records),256,256) and np.isfinite(p['maps']).all()
            assert np.isfinite(p['scores']).all()
            assert np.array_equal(p['scores']>metrics['threshold'],[bool(r['prediction']) for r in records])
            for key in ['image_auroc','image_ap','pixel_auroc','pixel_ap','aupro_030','test_fpr','test_fnr']:
                assert 0<=metrics[key]<=1.000001,(key,metrics[key])
            train={r['id'] for r in m['reference_pool']}; cal={r['id'] for r in m['calibration']}; test={r['id'] for r in m['test']}
            assert not train&cal and not train&test and not cal&test
            if shot: assert metrics['reference_ids']==[r['id'] for r in m['reference_pool'][seed*shot:(seed+1)*shot]]
            counts[method]=counts.get(method,0)+1
        except Exception as exc:
            errors.append({'run': directory.relative_to(SSD).as_posix(), 'error': type(exc).__name__})
    for cat in CATEGORIES:
        m=manifest(cat)
        for r in m['test']:
            if r['label'] and not mask(r).any(): tiny.append({'category':cat,'id':r['id']})
    result={'expected_runs':len(expected),'verified_runs':sum(counts.values()),'method_counts':counts,
            'errors':errors,'all_checks_passed':not errors,'anomalous_masks_empty_after_nearest_resize_256':tiny,
            'storage_paths':{name:name for name in ['datasets','weights','cache','runs']}}
    dump(ROOT/'results/completion_audit.json',result)
    print(json.dumps(result,indent=2))
    if errors: raise SystemExit(1)

if __name__=='__main__': main()

"""Fixed, normal-calibrated image score fusion; retain DINO pixel localization.

The 0.5/0.5 weights are fixed before examining AnomalyCLIP test results. No test
labels enter normalization or calibration. This is an exploratory extension.
"""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from .common import ROOT,SSD,CATEGORIES,dump,normal_threshold

def main():
    for cat in CATEGORIES:
        clip=SSD/'runs/anomalyclip/clean'/cat/'0shot_seed0'
        cp=np.load(clip/'predictions.npz'); cr=json.loads((clip/'predictions.json').read_text())
        for seed in range(3):
            base=SSD/'runs/dino_last/clean'/cat/f'8shot_seed{seed}'
            out=SSD/'runs/dino_clip_fusion/clean'/cat/f'8shot_seed{seed}'
            if (out/'metrics.json').exists(): continue
            dp=np.load(base/'predictions.npz'); rows=json.loads((base/'predictions.json').read_text())
            assert [r['id'] for r in rows]==[r['id'] for r in cr]
            dc,cc=dp['calibration_scores'],cp['calibration_scores']
            dm,ds=float(dc.mean()),max(float(dc.std()),1e-6)
            cm,cs=float(cc.mean()),max(float(cc.std()),1e-6)
            cal=.5*(dc-dm)/ds+.5*(cc-cm)/cs
            scores=.5*(dp['scores']-dm)/ds+.5*(cp['scores']-cm)/cs
            threshold=normal_threshold(cal); pred=scores>threshold
            y=np.array([r['label'] for r in rows]); metrics=json.loads((base/'metrics.json').read_text())
            metrics.update(method='DINO-CLIP-scorefusion',threshold=threshold,
                image_auroc=float(roc_auc_score(y,scores)),image_ap=float(average_precision_score(y,scores)),
                test_fpr=float(pred[y==0].mean()),test_fnr=float((~pred[y==1]).mean()),
                calibration_fpr=float((cal>threshold).mean()),
                fusion={'weights':[.5,.5],'normalization':'normal calibration mean and population standard deviation',
                        'dino_mean_std':[dm,ds],'clip_mean_std':[cm,cs],
                        'pixel_map_source':'unchanged DINO-last 8-shot map; pixel metrics inherited exactly',
                        'status':'exploratory fixed-weight image scoring extension'})
            out.mkdir(exist_ok=True,parents=True)
            for r,s,p in zip(rows,scores,pred):
                r.update(score=float(s),prediction=int(p),error=('FP' if p else 'FN') if p!=r['label'] else 'correct')
            np.savez_compressed(out/'predictions.npz',scores=scores,maps=dp['maps'],calibration_scores=cal)
            dump(out/'predictions.json',rows); dump(out/'metrics.json',metrics)
            print(cat,seed,metrics['image_auroc'],flush=True)

if __name__=='__main__': main()

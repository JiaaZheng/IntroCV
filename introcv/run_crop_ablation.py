"""Separate the effects of higher-resolution query views and normal-view bank expansion."""
import json
import time
from pathlib import Path
import numpy as np
import torch

from .common import SSD, CATEGORIES, manifest, dump, evaluate
from .run_dino import Memory, score_set
from .run_crop_study import BASE, score_crops, foreground_cache
from src.utils import limit_cpu_threads


def main():
    limit_cpu_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    for cat in CATEGORIES:
        m=manifest(cat); cache=BASE/'cache'/cat;clean=SSD/'cache/dinov2/clean'/cat
        arrays={split:np.load(clean/f'{split}_last.npy',mmap_mode='r') for split in ['reference','calibration','test']}
        tiles={split:np.load(cache/f'{split}.npy',mmap_mode='r') for split in ['reference','calibration','test']}
        keep={split:foreground_cache(cat,split,arrays[split]) for split in ['calibration','test']}
        for seed in range(3):
            ref=np.array(arrays['reference'][seed*64:(seed+1)*64]).reshape(-1,384)
            for variant in ['fixedbank','bankonly']:
                out=BASE/'ablations'/variant/cat/f'8shot_seed{seed}'
                if (out/'metrics.json').exists():continue
                start=time.perf_counter()
                with np.load(SSD/'runs/dino_last/clean'/cat/f'8shot_seed{seed}'/'predictions.npz') as b:
                    bs,bm,bc=b['scores'],b['maps'],b['calibration_scores']
                bank=ref if variant=='fixedbank' else np.concatenate([ref,np.array(tiles['reference'][seed*256:(seed+1)*256]).reshape(-1,384)])
                memory=Memory(bank)
                if variant=='fixedbank':
                    check,global_cal_maps,_,_=score_set(arrays['calibration'],arrays['calibration'],memory)
                    assert np.allclose(check,bc,atol=2e-6)
                    cs,cm,_=score_crops(tiles['calibration'],keep['calibration'],memory,bc,global_cal_maps)
                    ts,tm,_=score_crops(tiles['test'],keep['test'],memory,bs,bm)
                else:
                    cs,cm,_,_=score_set(arrays['calibration'],arrays['calibration'],memory)
                    ts,tm,_,_=score_set(arrays['test'],arrays['test'],memory)
                meta=dict(method='AnomalyDINO-crop-ablation-'+variant,category=cat,seed=seed,shot=8,corruption='clean',
                    reference_ids=[r['id'] for r in m['reference_pool'][seed*8:(seed+1)*8]],
                    calibration_ids=[r['id'] for r in m['calibration']],
                    intervention=('add crop query views with original fixed bank' if variant=='fixedbank' else 'expand normal-view bank; global query only'),
                    bank_mb=len(bank)*384*4/1024**2,bank_vectors=len(bank),
                    elapsed_scoring_setup_and_evaluation_input_s=time.perf_counter()-start,
                    thresholds='recalibrated from 64 normal whole-image outputs, no defect labels')
                metrics,pred,_=evaluate(m['test'],ts,tm,cs,cm,meta)
                out.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(out/'predictions.npz',scores=ts,maps=tm.astype(np.float16),calibration_scores=cs)
                dump(out/'predictions.json',[dict(r,score=float(s),prediction=int(p),error=('FP' if p else 'FN') if p!=r['label'] else 'correct') for r,s,p in zip(m['test'],ts,pred)])
                dump(out/'metrics.json',metrics)
                print('DONE',variant,cat,seed,metrics['image_auroc'],metrics['test_fpr'],metrics['test_fnr'],flush=True)
                del memory


if __name__=='__main__':main()

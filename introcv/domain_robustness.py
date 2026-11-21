"""All-VisA object-domain analysis with unchanged clean-normal thresholds.

Evaluate the global DINO baseline under darkening and blur on every category
and reference selection. Normal references and calibration remain clean.
These synthetic shifts do not establish real capture or unseen-class transfer.
"""
import argparse
import json
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

from .common import ROOT, SSD, CATEGORIES, MANDATORY, manifest, dump, evaluate, read_rgb
from .run_dino import Memory, score_set
from .final_analysis import load
from src.utils import limit_cpu_threads

GROUPS={
    'Single objects':['cashew','chewinggum','fryum','pipe_fryum'],
    'Multiple instances':['candle','capsules','macaroni1','macaroni2'],
    'PCBs':['pcb1','pcb2','pcb3','pcb4'],
}
PUBLIC=ROOT/'results/domain_robustness'
RUNS=SSD/'final_studies/domain_robustness/runs'


def run():
    limit_cpu_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    for cat in CATEGORIES:
        m=manifest(cat);clean=SSD/'cache/dinov2/clean'/cat
        ref=np.load(clean/'reference_last.npy',mmap_mode='r')
        cal=np.load(clean/'calibration_last.npy',mmap_mode='r')
        tests={condition:np.load(SSD/'cache/dinov2'/condition/cat/'test_last.npy',mmap_mode='r') for condition in ['dark','blur']}
        for condition in tests:
            cache_meta=json.loads((SSD/'cache/dinov2'/condition/cat/'test.json').read_text())
            assert [r['id'] for r in cache_meta['records']]==[r['id'] for r in m['test']]
        for seed in range(3):
            if all((RUNS/condition/cat/f'8shot_seed{seed}'/'metrics.json').exists() for condition in tests):continue
            _,baseline,bm=load('baseline',cat,seed)
            memory=Memory(ref[seed*64:(seed+1)*64].reshape(-1,384))
            check,cm,_,_=score_set(cal,cal,memory)
            cs=baseline['calibration_scores']
            assert np.allclose(check,cs,atol=2e-6)
            for condition,features in tests.items():
                out=RUNS/condition/cat/f'8shot_seed{seed}'
                if (out/'metrics.json').exists():continue
                scores,maps,search_s,mask_s=score_set(features,features,memory)
                metadata=dict(method='AnomalyDINO-last',category=cat,shot=8,seed=seed,corruption=condition,
                    reference_ids=bm['reference_ids'],calibration_ids=[r['id'] for r in m['calibration']],
                    normal_reference_condition='clean',calibration_condition='clean',
                    threshold_policy='exact original clean-normal image threshold; no test recalibration',
                    dark_intensity_factor=.65,blur_sigma_model_pixels=1.5,
                    shift_application='RGB square-448 input, same saved test IDs and unchanged GT',
                    scoring_ms_per_image=search_s/len(scores)*1000,masking_ms_per_image=mask_s/len(scores)*1000,
                    code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
                metrics,pred,_=evaluate(m['test'],scores,maps,cs,cm,metadata)
                assert metrics['threshold']==bm['threshold']
                assert abs(metrics['pixel_threshold']-bm['pixel_threshold'])<2e-6
                metrics['pixel_threshold']=bm['pixel_threshold']
                out.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(out/'predictions.npz',scores=scores,maps=maps.astype(np.float16),calibration_scores=cs)
                dump(out/'predictions.json',[dict(r,score=float(s),prediction=int(p),error=('FP' if p else 'FN') if p!=r['label'] else 'correct') for r,s,p in zip(m['test'],scores,pred)])
                dump(out/'metrics.json',metrics)
                print('DONE',condition,cat,seed,metrics['image_auroc'],metrics['test_fpr'],metrics['test_fnr'],flush=True)
            del memory


def analyze():
    PUBLIC.mkdir(parents=True,exist_ok=True)
    rows=[];verified=[];parity=[]
    metrics_keys=['image_auroc','image_ap','pixel_auroc','pixel_ap','aupro_030','test_fpr','test_fnr']
    for cat in CATEGORIES:
        group=next(name for name,cats in GROUPS.items() if cat in cats)
        m=manifest(cat)
        cal_ids={r['id'] for r in m['calibration']};test_ids={r['id'] for r in m['test']}
        assert not cal_ids&test_ids
        for seed in range(3):
            rec,base,bm=load('baseline',cat,seed)
            rows.append(dict(category=cat,domain=group,seed=seed,condition='clean',**{k:bm[k] for k in metrics_keys}))
            for condition in ['dark','blur']:
                path=RUNS/condition/cat/f'8shot_seed{seed}'
                meta=json.loads((path/'metrics.json').read_text())
                records=json.loads((path/'predictions.json').read_text())
                with np.load(path/'predictions.npz') as p:
                    scores=p['scores'];cal=p['calibration_scores'];maps=p['maps']
                assert [r['id'] for r in records]==[r['id'] for r in rec]
                assert meta['reference_ids']==bm['reference_ids']
                assert meta['threshold']==bm['threshold']
                assert np.array_equal(cal,base['calibration_scores'])
                assert set(meta['calibration_ids'])==cal_ids
                assert not set(meta['reference_ids'])&(cal_ids|test_ids)
                assert maps.shape==(len(records),256,256) and np.isfinite(maps).all()
                y=np.asarray([r['label'] for r in records],bool);pred=scores>bm['threshold']
                assert abs(roc_auc_score(y,scores)-meta['image_auroc'])<1e-10
                assert abs(pred[~y].mean()-meta['test_fpr'])<1e-10
                assert abs((~pred[y]).mean()-meta['test_fnr'])<1e-10
                assert np.array_equal(pred,[r['prediction'] for r in records])
                verified.append(dict(category=cat,seed=seed,condition=condition))
                rows.append(dict(category=cat,domain=group,seed=seed,condition=condition,**{k:meta[k] for k in metrics_keys}))
                old=SSD/'runs/dino_last'/condition/cat/f'8shot_seed{seed}'/'predictions.npz'
                if old.exists():
                    with np.load(old) as p:diff=float(np.max(abs(p['scores']-scores)))
                    assert diff<2e-6
                    parity.append(dict(category=cat,seed=seed,condition=condition,max_score_difference=diff))
    frame=pd.DataFrame(rows);assert len(frame)==108 and len(verified)==72 and len(parity)==12
    frame.to_csv(PUBLIC/'per_category.csv',index=False)
    grouped=frame.groupby(['domain','condition','seed'])[metrics_keys].mean().reset_index()
    grouped.to_csv(PUBLIC/'per_domain_seed.csv',index=False)
    summary=[]
    for (domain,condition),g in grouped.groupby(['domain','condition']):
        row=dict(domain=domain,condition=condition,categories=4,seeds=3)
        for k in metrics_keys:row[k+'_mean']=float(g[k].mean());row[k+'_std']=float(g[k].std(ddof=1))
        summary.append(row)
    out=pd.DataFrame(summary);out.to_csv(PUBLIC/'summary.csv',index=False)
    overall=frame.groupby(['condition','seed'])[metrics_keys].mean().groupby('condition').agg(['mean','std'])
    overall.to_csv(PUBLIC/'overall.csv')
    # Show crop gains and regressions across the same groups, under clean conditions.
    clean=pd.read_csv(ROOT/'results/final_visuals/method_metrics.csv')
    clean=clean[(clean.scope=='all12')&clean.method.isin(['baseline','crops'])].copy()
    clean['domain']=clean.category.map({c:d for d,cats in GROUPS.items() for c in cats})
    clean_domains=clean.groupby(['domain','method','seed'])[metrics_keys].mean().reset_index()
    clean_domains.to_csv(PUBLIC/'clean_method_domains.csv',index=False)
    dump(PUBLIC/'protocol.json',dict(domains=GROUPS,domain_status='Explicit analysis groups, not official ground-truth domain labels',
        dataset='VisA only; no additional evaluation dataset downloaded',
        method='Global DINO baseline; frozen backbone, 8 references, selections 0/1/2',
        conditions={'clean':'unchanged','dark':'RGB intensity x0.65','blur':'Gaussian sigma=1.5 at model input resolution'},
        thresholds='Original clean calibration, fixed across all test conditions; references and calibration never corrupted',
        averaging='Four categories equally weighted within domain and seed; mean/sample SD across three reference selections',
        limitations='Synthetic shifts, not real captures. Each category retains its own normal references. Not unseen-category or shared-memory transfer. Crop variant compared by domain on clean data only.'))
    dump(PUBLIC/'audit.json',dict(all_checks_passed=True,verified_stress_runs=72,clean_runs_reused=36,
        covered_categories=12,covered_domains=3,seeds=3,legacy_stress_runs_reproduced=12,
        newly_covered_configurations=60,total_distinct_project_configurations=624,
        identical_test_ids=True,disjoint_normal_calibration=True,clean_thresholds_unchanged=True,
        legacy_parity=parity,checked_runs=verified,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,k,title in zip(axes,['image_auroc','test_fpr','test_fnr'],['Image AUROC','False-positive rate','False-negative rate']):
        for j,(cond,color) in enumerate([('clean','#087f8c'),('dark','#d88c26'),('blur','#b84553')]):
            sub=out[out.condition==cond].set_index('domain').reindex(GROUPS)
            ax.bar(np.arange(3)+(j-1)*.24,sub[k+'_mean']*100,width=.23,yerr=sub[k+'_std']*100,capsize=3,color=color,label=cond)
        ax.set_title(title);ax.set_xticks(range(3),['Single\nobjects','Multiple\ninstances','PCBs']);ax.set_ylabel('%');ax.grid(axis='y',alpha=.15)
    axes[0].legend(frameon=False,fontsize=9)
    fig.text(.015,.012,'VisA only, all 12 categories. Global DINO, 8 references, 3 selections. Clean-normal thresholds stay fixed under intensity x0.65 and Gaussian blur sigma=1.5.',fontsize=9)
    fig.tight_layout(rect=(0,.055,1,1));fig.savefig(PUBLIC/'object_domain_robustness.png',dpi=220);fig.savefig(PUBLIC/'object_domain_robustness.pdf', metadata={'CreationDate': None})
    fig.set_size_inches(7,2.5)
    for text in fig.texts:text.set_visible(False)
    for ax in axes:
        ax.title.set_fontsize(8);ax.yaxis.label.set_fontsize(8);ax.tick_params(labelsize=7.5)
        if ax.get_legend():plt.setp(ax.get_legend().get_texts(),fontsize=7)
    fig.tight_layout(pad=.4);fig.savefig(PUBLIC/'object_domain_robustness_report.png',dpi=300);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,k,title in zip(axes,['image_auroc','pixel_ap','test_fnr'],['Image AUROC','Pixel AP','False-negative rate']):
        for j,(method,color) in enumerate([('baseline','#087f8c'),('crops','#d88c26')]):
            sub=clean_domains[clean_domains.method==method].groupby('domain')[k].agg(['mean','std']).reindex(GROUPS)
            ax.bar(np.arange(3)+(j-.5)*.3,sub['mean']*100,width=.29,yerr=sub['std']*100,capsize=3,color=color,label='Global DINO' if method=='baseline' else 'Global + crops')
        ax.set_title(title);ax.set_xticks(range(3),['Single\nobjects','Multiple\ninstances','PCBs']);ax.set_ylabel('%');ax.grid(axis='y',alpha=.15)
    axes[0].legend(frameon=False,fontsize=9)
    fig.text(.015,.012,'Clean VisA, all 12 categories, 8 references, 3 selections. Four categories per analysis domain. Crop shift robustness is not claimed from these clean comparisons.',fontsize=9)
    fig.tight_layout(rect=(0,.055,1,1));fig.savefig(PUBLIC/'clean_domain_comparison.png',dpi=220);fig.savefig(PUBLIC/'clean_domain_comparison.pdf', metadata={'CreationDate': None});plt.close(fig)
    print(out[['domain','condition','image_auroc_mean','test_fpr_mean','test_fnr_mean']].to_string(index=False))
    print('DOMAIN AUDIT PASS: 12 categories, 3 domains, 3 selections, 72 stress evaluations',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--analyze-only',action='store_true');args=parser.parse_args()
    if not args.analyze_only:run()
    analyze()

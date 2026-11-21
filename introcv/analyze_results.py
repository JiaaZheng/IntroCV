"""Build auditable summary tables, figures and an error catalog from saved runs."""
import csv
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import ROOT, SSD, CATEGORIES, MANDATORY, read_rgb, mask, dump, portable

OUT=ROOT/'results'; FIG=OUT/'figures'
METRICS=['image_auroc','image_ap','pixel_auroc','pixel_ap','aupro_030','test_fpr','test_fnr']

def overlay(image,am,threshold):
    im=cv2.resize(image,(256,256))
    relative=np.clip(am/max(threshold,1e-8)/2,0,1)
    color=cv2.cvtColor(cv2.applyColorMap((relative*255).astype(np.uint8),cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)
    return (.55*im+.45*color).astype(np.uint8)

def load_run(method,cat,shot=8,seed=0):
    if method=='anomalyclip': shot=0
    directory=SSD/'runs'/method/'clean'/cat/f'{shot}shot_seed{seed}'
    return (json.loads((directory/'predictions.json').read_text()),
            np.load(directory/'predictions.npz'),json.loads((directory/'metrics.json').read_text()))

def comparison(categories,methods,name):
    fig,axes=plt.subplots(len(categories),len(methods)+2,figsize=(3*(len(methods)+2),3*len(categories)),squeeze=False)
    for i,cat in enumerate(categories):
        runs=[load_run(method,cat) for method in methods]
        records=runs[0][0]; idx=next(j for j,r in enumerate(records) if r['label'])
        im=read_rgb(records[idx]['path']); gt=mask(records[idx])
        axes[i,0].imshow(im); axes[i,0].set_title(f'{cat}: input',fontsize=12)
        axes[i,1].imshow(gt,cmap='gray',vmin=0,vmax=1); axes[i,1].set_title('Ground-truth defect',fontsize=12)
        for j,(method,(_,pred,metrics)) in enumerate(zip(methods,runs),2):
            am=pred['maps'][idx].astype(float)
            axes[i,j].imshow(overlay(im,am,metrics['pixel_threshold']))
            axes[i,j].set_title({'template':'Template + ECC','autoencoder':'Autoencoder','dino_last':'AnomalyDINO','anomalyclip':'AnomalyCLIP'}.get(method,method),fontsize=12)
        for ax in axes[i]: ax.axis('off')
    fig.text(.02,.01,'Fixed first anomalous test image per category. Heat colors: 0–2× normal-calibrated pixel threshold; no per-image rescaling.',fontsize=10)
    fig.tight_layout(rect=(0,.035,1,1)); fig.savefig(FIG/name,dpi=180,bbox_inches='tight'); plt.close(fig)

def main():
    OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    rows=[]
    for p in (SSD/'runs').glob('*/*/*/*/metrics.json'):
        r=portable(json.loads(p.read_text())); r['run_path']=str(p.parent.relative_to(SSD)); rows.append(r)
    if not rows: raise ValueError('No completed experiment results')
    df=pd.DataFrame(rows); df.to_csv(OUT/'all_runs.csv',index=False)
    clean=df[df.corruption=='clean'].copy()
    macro=[]
    for scope,categories in [('mandatory6',MANDATORY),('all12',CATEGORIES)]:
        data=clean[clean.category.isin(categories)]
        for (method,shot),g in data.groupby(['method','shot']):
            if g.category.nunique()!=len(categories): continue
            seedmeans=g.groupby('seed')[METRICS].mean()
            row={'scope':scope,'method':method,'shot':int(shot),'categories':len(categories),'seeds':len(seedmeans)}
            for metric in METRICS:
                row[metric+'_mean']=float(seedmeans[metric].mean())
                row[metric+'_std']=float(seedmeans[metric].std(ddof=1)) if len(seedmeans)>1 else 0.
            macro.append(row)
    summary=pd.DataFrame(macro); summary.to_csv(OUT/'summary.csv',index=False)
    clean.groupby(['method','shot','category'])[METRICS].agg(['mean','std']).to_csv(OUT/'per_category.csv')
    metrics_json={'rows':macro,'protocol':json.loads((ROOT/'configs/data_audit.json').read_text()),'complete_run_count':len(df)}
    dump(OUT/'summary.json',metrics_json)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for scope,color in [('mandatory6','#087f8c'),('all12','#ea8c35')]:
        sub=summary[(summary.method=='AnomalyDINO-last')&(summary.scope==scope)].sort_values('shot')
        for ax,metric,title in zip(axes,['image_auroc','pixel_ap','aupro_030'],['Image AUROC','Pixel AP','AUPRO @ FPR ≤ 0.30']):
            ax.errorbar(sub.shot,sub[metric+'_mean']*100,yerr=sub[metric+'_std']*100,marker='o',capsize=4,color=color,label=scope)
            ax.set(title=title,xlabel='Normal reference images',ylabel='%'); ax.set_xticks([1,2,4,8]); ax.grid(alpha=.15)
    axes[0].legend(frameon=False); fig.tight_layout(); fig.savefig(FIG/'fewshot_curves.png',dpi=200); plt.close(fig)
    selected=['template','autoencoder','AnomalyDINO-last','AnomalyCLIP','AnomalyDINO-random25','AnomalyDINO-coreset','AnomalyDINO-multi']
    sub=summary[(summary.scope=='all12')&summary.method.isin(selected)&((summary.shot==8)|(summary.method=='AnomalyCLIP'))].copy()
    if len(sub):
        fig,axes=plt.subplots(1,3,figsize=(15,4))
        labels=[x.replace('AnomalyDINO-','DINO\n').replace('AnomalyCLIP','CLIP\n0-shot') for x in sub.method]
        for ax,metric,title in zip(axes,['image_auroc','pixel_ap','aupro_030'],['Image detection AUROC','Pixel localization AP','Region localization AUPRO']):
            ax.bar(range(len(sub)),sub[metric+'_mean']*100,yerr=sub[metric+'_std']*100,color='#087f8c',capsize=3)
            ax.set_xticks(range(len(sub)),labels,rotation=25,ha='right',fontsize=9); ax.set(title=title,ylabel='%'); ax.set_ylim(0,105)
        fig.suptitle('VisA: twelve categories. Baselines/DINO: 8-shot × 3 seeds. CLIP: zero-shot, fixed released weights.',fontsize=11)
        fig.tight_layout(); fig.savefig(FIG/'method_comparison.png',dpi=180); plt.close(fig)
    efficiency=[]
    for (method,shot),g in clean.groupby(['method','shot']):
        if int(shot)!=8 or not method.startswith('AnomalyDINO'): continue
        efficiency.append({'method':method,'bank_mb':g.bank_mb.mean(),'bank_vectors':g.bank_vectors.mean(),
                           'feature_ms':g.feature_ms_per_image.mean(),'search_ms':g.scoring_ms_per_image.mean(),
                           'mask_ms':g.masking_ms_per_image.mean(),'setup_s':g.memory_setup_s.mean()})
    pd.DataFrame(efficiency).to_csv(OUT/'efficiency.csv',index=False)
    robust=df[(df.method=='AnomalyDINO-last')&(df.shot==8)&(df.seed==0)&df.category.isin(MANDATORY)]
    robust.groupby('corruption')[METRICS].mean().to_csv(OUT/'robustness.csv')
    # Fixed-image comparisons make the image selection independent of model success.
    for cats,methods,name in [(MANDATORY,['template','autoencoder','dino_last','anomalyclip'],'qualitative_mandatory.png'),
                              (['pcb1','pcb2','pcb3','pcb4'],['dino_last','anomalyclip'],'qualitative_pcb.png'),
                              (['cashew'],['template','autoencoder','dino_last'],'cashew_baseline_comparison.png')]:
        try: comparison(cats,methods,name)
        except FileNotFoundError: pass
    errors=[]
    for cat in CATEGORIES:
        try: records,pred,metrics=load_run('dino_last',cat)
        except FileNotFoundError: continue
        for idx,r in enumerate(records):
            if r['error']=='correct': continue
            gt=mask(r); am=pred['maps'][idx].astype(float)
            if r['error']=='FN':
                cause='tiny defect (mask <0.5% of image)' if gt.mean()<.005 else 'defect score below normal-calibrated threshold'
            else:
                border=np.ones_like(am,bool); border[26:-26,26:-26]=False
                hotspot=am>=np.quantile(am,.99)
                cause='border-dominated response' if border[hotspot].mean()>.65 else 'normal appearance mismatch; visual review required'
            errors.append(dict(r,index=idx,threshold=metrics['threshold'],pixel_threshold=metrics['pixel_threshold'],
                               ground_truth_area_fraction=float(gt.mean()),category_of_failure=cause,
                               margin=abs(r['score']-metrics['threshold'])))
    errors.sort(key=lambda r:-r['margin'])
    chosen=[]
    for rank in [0,1]:
        for cat in CATEGORIES:
            for kind in ['FP','FN']:
                candidates=[x for x in errors if x['category']==cat and x['error']==kind]
                if len(candidates)>rank: chosen.append(candidates[rank])
    chosen=chosen[:32]
    dump(OUT/'failure_catalog.json',chosen)
    for start in range(0,len(chosen),8):
        page=chosen[start:start+8]
        fig,axes=plt.subplots(len(page),3,figsize=(9,2.5*len(page)),squeeze=False)
        for row,(r,ax) in enumerate(zip(page,axes)):
            _,pred,_=load_run('dino_last',r['category']); im=read_rgb(r['path'])
            ax[0].imshow(im); ax[0].set_title(f'{r["category"]} {r["error"]} | {Path(r["path"]).name}',fontsize=10)
            ax[1].imshow(mask(r),cmap='gray',vmin=0,vmax=1); ax[1].set_title('Ground truth',fontsize=10)
            ax[2].imshow(overlay(im,pred['maps'][r['index']],r['pixel_threshold']))
            ax[2].set_title(f'score {r["score"]:.3f} / threshold {r["threshold"]:.3f}',fontsize=10)
            for a in ax: a.axis('off')
        fig.tight_layout(); fig.savefig(FIG/f'failure_catalog_{start//8+1}.png',dpi=120); plt.close(fig)
    print(summary.to_string(index=False))
    print('SAVED',OUT,'runs',len(df),'catalogued failures',len(chosen))

if __name__=='__main__': main()

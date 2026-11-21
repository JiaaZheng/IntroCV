"""Publish readable, traceable success/failure panels and an offline Final gallery."""
import html
import json
import textwrap
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages
from scipy.ndimage import label

from .common import ROOT, SSD, CATEGORIES, manifest, mask, storage_path, dump
from .final_analysis import OUT, SIZE_NAMES, load

COLORS = {'TP':'#087f6b','TN':'#3175a8','FP':'#c57912','FN':'#bd3546'}
NAMES = {'baseline':'Global DINO','multi':'Multi-layer','nomask':'No mask',
         'fusion':'DINO + CLIP','crops':'Global + crops',
         'fixedbank':'Crop queries / fixed bank','bankonly':'Expanded bank / global query'}
HEAT = plt.get_cmap('inferno')
FIG = OUT/'figures'
PANELS = OUT/'cases'


def save(fig, name):
    fig.savefig(FIG/(name+'.png'), dpi=200, facecolor='white', bbox_inches='tight')
    fig.savefig(FIG/(name+'.pdf'), dpi=180, facecolor='white', bbox_inches='tight', metadata={'CreationDate': None})
    plt.close(fig)


def images(record, amap):
    rgb = cv2.cvtColor(cv2.imread(str(storage_path(record['path']))), cv2.COLOR_BGR2RGB)
    h,w = rgb.shape[:2]
    if record.get('mask'):
        gt = cv2.imread(str(storage_path(record['mask'])), cv2.IMREAD_GRAYSCALE)>0
        assert gt.shape == (h,w)
    else:
        gt = np.zeros((h,w), bool)
    if gt.any():
        cc,n = label(gt)
        sizes = np.bincount(cc.ravel()); sizes[0]=0
        yy,xx = np.where(cc==sizes.argmax())
        x,y = (xx.min()+xx.max())/2,(yy.min()+yy.max())/2
        side = max(xx.max()-xx.min()+1, yy.max()-yy.min()+1)*1.8
        side = max(side, min(h,w)*.18)
        basis = 'largest annotated connected component (display only)'
    else:
        y0,x0 = np.unravel_index(amap.argmax(), amap.shape)
        x,y = (x0+.5)*w/256,(y0+.5)*h/256
        side = min(h,w)*.28
        basis = 'highest-response location (display only)'
    side = int(min(side,w,h))
    x0 = int(np.clip(x-side/2,0,w-side)); y0 = int(np.clip(y-side/2,0,h-side))
    box=(x0,y0,x0+side,y0+side)
    return rgb,gt,box,basis


def contours(ax, gt, color='#00e5ff'):
    if gt.any() and not gt.all():
        ax.contour(gt.astype(float), levels=[.5], colors=[color], linewidths=1.1)


def overlay(rgb, amap, tau):
    normalized = cv2.resize(amap.astype(np.float32), (rgb.shape[1],rgb.shape[0])) / tau
    heat = (HEAT(np.clip(normalized/2,0,1))[...,:3]*255)
    return np.clip(.55*rgb+.45*heat,0,255).astype(np.uint8)


def default_note(case):
    kind=case['outcome']
    if kind=='TP':
        observed=f"Defect detected: image score exceeds the threshold. The thresholded map covers {case['display_pixel_recall']*100:.1f}% of annotated defect pixels."
        hypothesis='Normal-reference distances provide useful local contrast here. A correct image decision alone does not guarantee precise localization.'
    elif kind=='TN':
        observed='No annotated defect; the image score stays below the image threshold. Local map responses can still occur.'
        hypothesis='The selected normal reference bank covers this appearance sufficiently for the current image decision.'
    elif kind=='FN':
        observed=f"Missed defect: score is below the image threshold; annotated area is {case['area_fraction']*100:.3f}% of the image."
        hypothesis=('A small local signal may be weakened by patch resolution and pooling. This is a hypothesis; the crop study tests a related intervention.'
                    if case['area_fraction']<=.005 else
                    'This miss is not explained by tiny mask area alone. Descriptor sensitivity, normal coverage, masking and calibration can all contribute.')
    else:
        observed=f"False alarm on an annotation-normal image. The binary map marks {case['predicted_pixel_fraction']*100:.2f}% of the image as suspicious."
        hypothesis=('Most top responses lie at the outer image border; background sensitivity is a possible contributor.'
                    if case['image_border_hotspot_fraction']>.65 else
                    'Normal appearance variation may be insufficiently represented, or the normal-calibrated threshold may transfer imperfectly. Inspect references and paired ablations.')
    return observed,hypothesis


def case_figure(case, records, data, metrics, notes):
    record=records[case['index']]
    assert record['id']==case['id']
    amap=data['maps'][case['index']].astype(np.float32)
    rgb,gt,box,basis=images(record,amap)
    x0,y0,x1,y1=box
    full_heat=overlay(rgb,amap,metrics['pixel_threshold'])
    binary=cv2.resize((amap>metrics['pixel_threshold']).astype(np.uint8),
                      (rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_NEAREST)>0
    pred=rgb.copy(); pred[binary]=(.55*pred[binary]+.45*np.array([255,30,60])).astype(np.uint8)
    fig,axes=plt.subplots(2,3,figsize=(15,9))
    fig.subplots_adjust(left=.035,right=.91,top=.87,bottom=.21,hspace=.23,wspace=.07)
    title=f"{case['category']}  /  {case['outcome']}  /  {'Defective' if case['label'] else 'Normal'} image"
    fig.text(.035,.957,title,fontsize=22,weight='bold',color=COLORS[case['outcome']])
    op='>' if case['score']>case['threshold'] else '<='
    fig.text(.035,.918,f"Image score {case['score']:.6f} {op} threshold {case['threshold']:.6f}    |    Predicted {'NG' if case['score']>case['threshold'] else 'OK'}    |    8 references, selection 0",fontsize=12)
    values=[rgb,rgb,full_heat,pred,rgb[y0:y1,x0:x1],full_heat[y0:y1,x0:x1]]
    titles=['Input + zoom location','Ground truth (cyan outline)','Anomaly response','Binary prediction (red) + GT','Original-resolution detail + GT','Model-response zoom + GT']
    for ax,arr,title in zip(axes.ravel(),values,titles):
        ax.imshow(arr);ax.set_title(title,fontsize=12,pad=6);ax.axis('off')
    axes[0,0].add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='#ffc857',linewidth=2))
    contours(axes[0,1],gt);contours(axes[1,0],gt)
    contours(axes[1,1],gt[y0:y1,x0:x1]);contours(axes[1,2],gt[y0:y1,x0:x1])
    cax=fig.add_axes([.93,.36,.009,.36])
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=colors.Normalize(0,2),cmap=HEAT),cax=cax)
    cb.set_label('Map / normal pixel threshold',fontsize=9);cb.ax.tick_params(labelsize=8)
    note=notes.get(case['id'],{})
    observed,hypothesis=default_note(case)
    observed=note.get('observation',observed);hypothesis=note.get('hypothesis',hypothesis)
    fig.text(.035,.162,'Observed: '+textwrap.fill(observed,155),fontsize=10.5,va='top',linespacing=1.4)
    fig.text(.035,.111,'Interpretation: '+textwrap.fill(hypothesis,155),fontsize=10,va='top',linespacing=1.4)
    fig.text(.035,.054,f"Source: {case['id']}  |  ROI: {basis}",fontsize=8.5)
    fig.text(.035,.029,'Fixed 0-2x normal pixel-threshold heat scale; no per-image normalization. Zoom enlarges saved maps, not model resolution. VisA / CC BY 4.0.',fontsize=8.5)
    return fig,dict(case,roi_native_pixels=box,roi_basis=basis,observation=observed,
                    hypothesis=hypothesis,reviewed=bool(note.get('reviewed',False)))


def plots():
    frame=pd.read_csv(OUT/'image_diagnostics.csv')
    counts=pd.crosstab(frame.category,frame.outcome).reindex(index=CATEGORIES,columns=['TP','FN','FP','TN'],fill_value=0)
    fig,ax=plt.subplots(figsize=(8,5.3)); im=ax.imshow(counts.values,cmap='Blues',vmin=0)
    ax.set_xticks(range(4),['TP: detected defect','FN: missed defect','FP: false alarm','TN: accepted normal'],rotation=15,ha='right')
    ax.set_yticks(range(12),CATEGORIES)
    for i in range(12):
        for j in range(4):ax.text(j,i,str(counts.iloc[i,j]),ha='center',va='center',color='white' if counts.iloc[i,j]>counts.values.max()*.55 else '#17394a')
    ax.set_title('Every test image accounted for: 8 references, selection 0',pad=13)
    fig.colorbar(im,ax=ax,label='Number of images');fig.tight_layout();save(fig,'outcome_matrix')
    size=pd.read_csv(OUT/'size_summary.csv')
    summary=pd.read_csv(OUT/'method_summary.csv')
    complete=set(summary[summary.scope=='all12'].method)
    fig,ax=plt.subplots(figsize=(9,4.4))
    for name,color in [('baseline','#087f8c'),('multi','#79803c'),('crops','#cf692c')]:
        if name not in complete:continue
        sub=size[size.method==name].groupby('size_bin').recall.agg(['mean','std']).reindex(SIZE_NAMES)
        ax.errorbar(np.arange(4),sub['mean']*100,yerr=sub['std']*100,marker='o',capsize=4,label=NAMES[name],color=color)
    n=size[(size.method=='baseline')&(size.seed==0)].set_index('size_bin')['count']
    ax.set_xticks(range(4),[f'{s}\nn={int(n.get(s,0))}' for s in SIZE_NAMES]);ax.set_ylim(0,105)
    ax.set_ylabel('Image-level defect recall (%)');ax.set_xlabel('GT defect area / image at 256px evaluation')
    ax.set_title('Which defect sizes are actually missed?');ax.grid(alpha=.2);ax.legend(frameon=False)
    fig.text(.02,.01,'Pooled images in each size bin; mean +/- sample SD over 3 reference selections. Each method uses its own normal-calibrated image threshold.',fontsize=8)
    fig.tight_layout(rect=(0,.045,1,1));save(fig,'defect_size_recall')
    budget=pd.read_csv(OUT/'calibration_draws.csv')
    group=budget.groupby(['calibration_n','repeat'])[['test_fpr','test_fnr']].mean().groupby('calibration_n').agg(['mean','std'])
    fig,axes=plt.subplots(1,2,figsize=(10,3.8))
    for ax,metric,title in zip(axes,['test_fpr','test_fnr'],['False-positive rate','False-negative rate']):
        ax.errorbar(group.index,group[metric]['mean']*100,yerr=group[metric]['std']*100,marker='o',capsize=4,color='#087f8c')
        ax.set(title=title,xlabel='Normal calibration images',ylabel='%');ax.set_xticks([8,16,32,64]);ax.grid(alpha=.2)
    fig.text(.015,.01,'200 nested subset draws from the existing 64 normals. Fixed DINO scores: AUROC is unchanged. Error bars are calibration-draw SD, not a new-population confidence interval.',fontsize=8)
    fig.tight_layout(rect=(0,.07,1,1));save(fig,'calibration_budget')
    fig,ax=plt.subplots(figsize=(7.5,4.8))
    for name in ['baseline','multi','nomask','fusion','crops']:
        sub=summary[(summary.scope=='all12')&(summary.method==name)]
        if sub.empty:continue
        r=sub.iloc[0]
        ax.errorbar(r.test_fpr_mean*100,r.test_fnr_mean*100,
                    xerr=r.test_fpr_std*100,yerr=r.test_fnr_std*100,fmt='o',capsize=3,label=NAMES[name])
        ax.annotate(NAMES[name],(r.test_fpr_mean*100,r.test_fnr_mean*100),xytext=(6,6),textcoords='offset points',fontsize=9)
    ax.set(xlabel='False-positive rate (%)',ylabel='False-negative rate (%)',title='Operating-point trade-off: lower and left is better')
    ax.grid(alpha=.2);fig.text(.02,.015,'All 12 categories; category-macro mean +/- SD across 3 reference selections. Thresholds use normal calibration only.',fontsize=8)
    fig.tight_layout(rect=(0,.04,1,1));save(fig,'operating_tradeoff')
    transitions=pd.read_csv(OUT/'paired_transitions.csv')
    rows=[]
    for name in ['multi','nomask','fusion','crops']:
        s=transitions[transitions.method==name]
        if len(s)!=36:continue
        sums=s.groupby('seed')[['rescued_FN','new_FN','removed_FP','new_FP']].sum()
        rows.append((name,sums.mean(),sums.std(ddof=1)))
    fig,ax=plt.subplots(figsize=(10,4.3))
    for j,(metric,label_text,color) in enumerate([('rescued_FN','Misses recovered','#087f8c'),('new_FN','New misses','#bd3546'),('removed_FP','False alarms removed','#3175a8'),('new_FP','New false alarms','#d7922b')]):
        ax.bar(np.arange(len(rows))+(j-1.5)*.19,[r[1][metric] for r in rows],width=.18,yerr=[r[2][metric] for r in rows],capsize=2,label=label_text,color=color)
    ax.set_xticks(range(len(rows)),[NAMES[r[0]] for r in rows]);ax.set_ylabel('Images per full test set');ax.set_title('Paired changes from the global baseline');ax.legend(frameon=False,ncol=2,fontsize=9)
    fig.text(.02,.015,'Same images and reference identities; each method has its own normal-calibrated threshold. Mean +/- SD over 3 reference selections.',fontsize=8)
    fig.tight_layout(rect=(0,.05,1,1));save(fig,'paired_changes')


def compact_report(cases, runs):
    # Two successes and two failures, with a zoom for each, fit a full-width report figure.
    wanted=[('cashew','TP'),('pipe_fryum','TN'),('candle','FN'),('pcb1','FP')]
    chosen=[next(c for c in cases if c['category']==cat and c['outcome']==kind) for cat,kind in wanted]
    fig,axes=plt.subplots(4,4,figsize=(10,7.2))
    for row,c in enumerate(chosen):
        rec,data,meta=runs[c['category']]
        amap=data['maps'][c['index']].astype(np.float32)
        rgb,gt,box,_=images(rec[c['index']],amap);x0,y0,x1,y1=box
        heat=overlay(rgb,amap,meta['pixel_threshold'])
        pred=cv2.resize((amap>meta['pixel_threshold']).astype(np.uint8),(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_NEAREST)
        values=[rgb,rgb[y0:y1,x0:x1],heat[y0:y1,x0:x1],pred[y0:y1,x0:x1]]
        for j,(ax,v) in enumerate(zip(axes[row],values)):
            ax.imshow(v,cmap='gray',vmin=0,vmax=1) if v.ndim==2 else ax.imshow(v)
            if j>0:contours(ax,gt[y0:y1,x0:x1])
            ax.axis('off')
            if row==0:ax.set_title(['Input','Native detail + GT','Response detail + GT','Binary detail + GT'][j],fontsize=11)
        axes[row,0].text(-.04,.5,f"{c['category']} {c['outcome']}\nS/tau={c['score_ratio']:.2f}",transform=axes[row,0].transAxes,rotation=90,ha='right',va='center',fontsize=10,color=COLORS[c['outcome']])
    fig.subplots_adjust(left=.09,right=.99,bottom=.035,top=.95,wspace=.06,hspace=.12)
    fig.savefig(FIG/'report_success_failure.png',dpi=250,bbox_inches='tight');plt.close(fig)


def crop_comparison(cases, report=False):
    frame=pd.read_csv(OUT/'image_diagnostics.csv')
    if 'crops_outcome' not in frame:return []
    picked=[]
    # Explicitly show improvement AND regressions; no assertion of universal gains.
    for a,b in ([('FN','TP'),('TP','FN')] if report else [('FN','TP'),('TN','FP'),('TP','FN'),('FP','TN')]):
        options=frame[(frame.outcome==a)&(frame.crops_outcome==b)].copy()
        if len(options):
            options['change']=(options.crops_score/options.crops_threshold-options.score/options.threshold).abs()
            options=options.sort_values(['change','category','id'])
            picked.append(options.iloc[len(options)//2].to_dict())
    if not picked:return []
    fig,axes=plt.subplots(len(picked),4,figsize=(12,2.7*len(picked)),squeeze=False)
    records=[]
    for row,c in enumerate(picked):
        cat=c['category'];rec,base,bm=load('baseline',cat)
        _,crop,cm=load('crops',cat)
        i=int(c['index'])
        roi_map=crop['maps'][i] if c['crops_outcome']=='FP' else base['maps'][i]
        rgb,gt,box,basis=images(rec[i],roi_map);x0,y0,x1,y1=box
        values=[rgb,rgb[y0:y1,x0:x1],overlay(rgb,base['maps'][i],bm['pixel_threshold'])[y0:y1,x0:x1],overlay(rgb,crop['maps'][i],cm['pixel_threshold'])[y0:y1,x0:x1]]
        titles=[f"{cat}: {c['outcome']} -> {c['crops_outcome']}",'Native detail + GT',
                f"Global {base['scores'][i]/bm['threshold']:.4f}x image tau",
                f"Crops {crop['scores'][i]/cm['threshold']:.4f}x image tau"]
        for j,(ax,v,t) in enumerate(zip(axes[row],values,titles)):
            ax.imshow(v);ax.set_title(t,fontsize=11);ax.axis('off')
            if j>0:contours(ax,gt[y0:y1,x0:x1])
        records.append(dict(id=c['id'],before=c['outcome'],after=c['crops_outcome'],selection='Median absolute change in score/threshold ratio within this paired transition; illustrative, not a random sample'))
    fig.text(.015,.01,'Cyan: GT. Each method uses its own normal-only pixel and image thresholds. Heat scale: 0-2x pixel threshold. Zoom is for display only.',fontsize=9)
    fig.tight_layout(rect=(0,.035,1,1));save(fig,'report_crop_pair' if report else 'crop_success_and_regression')
    return records


def gallery(cases, heroes):
    content=[]
    for i,c in enumerate(cases):
        title=f"{c['category']} / {c['outcome']} / {Path(c['id']).name}"
        content.append(f'''<article data-category="{html.escape(c['category'])}" data-outcome="{c['outcome']}"><a href="cases/{c['panel']}"><img loading="lazy" src="cases/{c['panel']}" alt="{html.escape(title)}"></a><h2>{html.escape(title)}</h2><p>Score {c['score']:.6f} / threshold {c['threshold']:.6f}</p><p>{html.escape(c['observation'])}</p><details><summary>Interpretation and provenance</summary><p>{html.escape(c['hypothesis'])}</p><p>Source: {html.escape(c['id'])}</p><p>Selection: {html.escape(c['selection'])}</p><p>Visual review: {'reviewed' if c['reviewed'] else 'numerical observations; interpretation is a hypothesis'}</p></details></article>''')
    options=''.join(f'<option>{html.escape(c)}</option>' for c in CATEGORIES)
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Final inspection case study</title><style>body{font:16px/1.6 system-ui;margin:0;background:#f5f7f8;color:#17394a}main{max-width:1450px;margin:auto;padding:32px}h1{font-size:36px;line-height:1.15}nav{position:sticky;top:0;background:#fff;padding:14px;display:flex;gap:18px;flex-wrap:wrap;border-bottom:1px solid #ccd4d7}select{font:inherit;padding:5px}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,550px),1fr));gap:24px}article{background:white;padding:16px}img{width:100%;height:auto}h2{font-size:19px}p{margin:8px 0}.lead{max-width:1000px}a{color:#087f8c}[hidden]{display:none!important}</style><main><h1>When inspection succeeds, and when it fails</h1><p class="lead">Actual VisA test predictions, 8 normal references, selection 0. TP: detected defect. FN: missed defect. FP: false alarm. TN: accepted normal. Image decisions and pixel localization are shown separately.</p><p class="lead">Cyan outlines are ground truth. Red pixels are thresholded predictions. Heat colors use 0-2 times the category's normal-calibrated pixel threshold, without per-image normalization. Zooms enlarge the display only. Annotated regions guide display ROIs, never inference or threshold selection.</p><p><a href="Final_Visual_Casebook.pdf">12-case PDF</a> · <a href="figures/defect_size_recall.png">Defect-size experiment</a> · <a href="figures/calibration_budget.png">Calibration-budget experiment</a> · <a href="figures/crop_success_and_regression.png">Crop improvements and regressions</a></p><nav><label>Category <select id="category"><option value="all">All</option>'''+options+'''</select></label><label>Outcome <select id="outcome"><option value="all">All</option><option>TP</option><option>FN</option><option>FP</option><option>TN</option></select></label><span id="count" aria-live="polite"></span></nav><section>'''+''.join(content)+'''</section><p>Data: VisA, Zou et al., ECCV 2022, CC BY 4.0. Interpretations describe observed symptoms or hypotheses, not established physical causes. Selection rules and experiment protocols are available in the accompanying JSON/CSV files.</p></main><script>const category=document.querySelector('#category'),outcome=document.querySelector('#outcome');function filter(){let n=0;document.querySelectorAll('article').forEach(a=>{a.hidden=!((category.value==='all'||a.dataset.category===category.value)&&(outcome.value==='all'||a.dataset.outcome===outcome.value));if(!a.hidden)n++});document.querySelector('#count').textContent=n+' cases'}category.addEventListener('change',filter);outcome.addEventListener('change',filter);filter();</script></html>'''
    if (ROOT/'results/domain_robustness/object_domain_robustness.png').exists():
        page=page.replace('</h1>','</h1><p><a href="../domain_robustness/object_domain_robustness.png">All-12 object-domain stress test</a> · <a href="../domain_robustness/clean_domain_comparison.png">Clean domain comparison</a></p>',1)
    (OUT/'index.html').write_text(page)


def main():
    FIG.mkdir(parents=True,exist_ok=True);PANELS.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    cases=json.loads((OUT/'cases.json').read_text())
    notes_path=OUT/'reviewed_notes.json'
    notes=json.loads(notes_path.read_text()) if notes_path.exists() else {}
    runs={cat:load('baseline',cat) for cat in CATEGORIES}
    heroes=[('cashew','TP'),('candle','TP'),('pipe_fryum','TN'),('cashew','FP'),('candle','FN'),('capsules','FN'),('chewinggum','FN'),('fryum','TP'),('pcb1','FP'),('pcb4','FN'),('macaroni1','FN'),('macaroni2','TP')]
    hero_ids=[next(c['id'] for c in cases if c['category']==cat and c['outcome']==kind) for cat,kind in heroes]
    updated=[]
    with PdfPages(OUT/'Final_Visual_Casebook.pdf',metadata={'Title':'Success and Failure Evidence for Few-Shot Inspection','Author':'Jia Zheng; Hanting Wang', 'CreationDate': None}) as pdf:
        for i,case in enumerate(cases):
            fig,entry=case_figure(case,*runs[case['category']],notes)
            name=f"{i+1:02d}_{case['category']}_{case['outcome']}.jpg"
            fig.savefig(PANELS/name,dpi=150,facecolor='white',pil_kwargs={'quality':90})
            entry['panel']=name;updated.append(entry)
            if case['id'] in hero_ids:pdf.savefig(fig,dpi=130,facecolor='white')
            plt.close(fig)
    dump(OUT/'case_manifest.json',updated)
    dump(OUT/'showcase_selection.json',hero_ids)
    plots();compact_report(updated,runs)
    # These two published panels use a 10-point base when computing tight layout.
    with plt.rc_context({'font.size': 10}):
        pairs=crop_comparison(updated)
        crop_comparison(updated, report=True)
    dump(OUT/'crop_showcase_selection.json',pairs)
    gallery(updated,hero_ids)
    print('VISUALS READY',len(updated),'cases;',len(hero_ids),'PDF pages',flush=True)


if __name__=='__main__':
    main()

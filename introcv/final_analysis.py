"""Matched success/failure, defect-size and calibration-budget evidence for Final."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score

from .common import ROOT, SSD, CATEGORIES, MANDATORY, manifest, mask, dump, normal_threshold

OUT = ROOT/'results/final_visuals'
SIZE_NAMES = ['Tiny <=0.1%', 'Small 0.1-0.5%', 'Medium 0.5-2%', 'Large >2%']
METHODS = {'baseline': 'dino_last', 'multi': 'dino_multi', 'nomask': 'dino_nomask',
           'fusion': 'dino_clip_fusion'}


def load(method, cat, seed=0):
    if method == 'crops':
        root = SSD/'final_studies/crops_v1/runs'/cat/f'8shot_seed{seed}'
    elif method in ['fixedbank','bankonly']:
        root = SSD/'final_studies/crops_v1/ablations'/method/cat/f'8shot_seed{seed}'
    else:
        root = SSD/'runs'/METHODS.get(method, method)/'clean'/cat/f'8shot_seed{seed}'
    with np.load(root/'predictions.npz') as data:
        values = {key: data[key] for key in data.files}
    records = json.loads((root/'predictions.json').read_text())
    metrics = json.loads((root/'metrics.json').read_text())
    assert len(records) == len(values['scores']) == len(values['maps'])
    assert np.allclose([r['score'] for r in records], values['scores'], atol=1e-7)
    pred = values['scores'] > metrics['threshold']
    assert np.array_equal(pred, [r['prediction'] for r in records])
    return records, values, metrics


def outcome(label_value, prediction):
    return ('TP' if prediction else 'FN') if label_value else ('FP' if prediction else 'TN')


def size_bin(area):
    return SIZE_NAMES[int(np.searchsorted([.001, .005, .02], area, side='left'))]


def diagnostic(record, amap, pixel_threshold):
    gt = mask(record)>0
    binary = amap > pixel_threshold
    inter = int((gt & binary).sum())
    union = int((gt | binary).sum())
    components, count = label(gt)
    component_sizes = np.bincount(components.ravel())[1:]
    peak = np.unravel_index(amap.argmax(), amap.shape)
    border = np.ones_like(gt); border[26:-26, 26:-26] = False
    hot = amap >= np.quantile(amap, .99)
    return dict(area_fraction=float(gt.mean()), component_count=int(count),
                largest_component_pixels=int(component_sizes.max()) if count else 0,
                display_pixel_recall=float(inter/gt.sum()) if gt.any() else None,
                display_pixel_iou=float(inter/union) if union else 1.,
                display_pixel_precision=float(inter/binary.sum()) if binary.any() else 0.,
                predicted_pixel_fraction=float(binary.mean()),
                peak_inside_gt=bool(gt[peak]) if gt.any() else None,
                image_border_hotspot_fraction=float(border[hot].mean()),
                map_max=float(amap.max()),
                metrics_source='FP16 saved map at 256px; display diagnostics, not headline FP32 metrics')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=200)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    image_rows, budget_rows, method_rows, transitions = [], [], [], []
    selected, size_rows, runtime_rows = [], [], []
    old_catalog = json.loads((ROOT/'results/failure_catalog.json').read_text())
    for ci, cat in enumerate(CATEGORIES):
        m = manifest(cat)
        area = np.asarray([mask(r).mean() for r in m['test']])
        for seed in range(3):
            records, base, meta = load('baseline', cat, seed)
            ids = [r['id'] for r in records]
            assert ids == [r['id'] for r in m['test']]
            y = np.asarray([r['label'] for r in records], bool)
            bs = base['scores']; bp = bs > meta['threshold']
            auroc = float(roc_auc_score(y, bs))
            models = {'baseline': (records, base, meta)}
            for method in ['multi', 'nomask', 'fusion', 'crops', 'fixedbank', 'bankonly']:
                try:
                    value = load(method, cat, seed)
                except FileNotFoundError:
                    continue
                assert [r['id'] for r in value[0]] == ids
                assert value[2]['reference_ids'] == meta['reference_ids']
                models[method] = value
            for name, (_, values, metrics) in models.items():
                if name == 'crops':
                    runtime_rows.append({
                        'category': cat, 'seed': seed, 'test_n': len(records),
                        'crop_feature_ms_per_image': metrics['crop_feature_ms_per_image'],
                        'crop_scoring_and_merge_ms_per_image': metrics['crop_scoring_and_merge_ms_per_image'],
                        'peak_gpu_mb': metrics['peak_gpu_mb'],
                    })
                p = values['scores'] > metrics['threshold']
                for scope in (['all12', 'mandatory6'] if cat in MANDATORY else ['all12']):
                    method_rows.append(dict(scope=scope, method=name, category=cat, seed=seed,
                        **{k: metrics[k] for k in ['image_auroc','image_ap','pixel_auroc','pixel_ap','aupro_030','test_fpr','test_fnr']},
                        TP=int((y & p).sum()), FN=int((y & ~p).sum()),
                        FP=int((~y & p).sum()), TN=int((~y & ~p).sum())))
                if name != 'baseline':
                    transitions.append(dict(method=name, category=cat, seed=seed,
                        baseline_FN=int((y & ~bp).sum()), rescued_FN=int((y & ~bp & p).sum()),
                        new_FN=int((y & bp & ~p).sum()),
                        baseline_FP=int((~y & bp).sum()), removed_FP=int((~y & bp & ~p).sum()),
                        new_FP=int((~y & ~bp & p).sum())))
                for group in SIZE_NAMES:
                    choose = y & np.array([size_bin(a)==group for a in area])
                    if choose.any():
                        size_rows.append(dict(method=name, category=cat, seed=seed, size_bin=group,
                            count=int(choose.sum()), detected=int(p[choose].sum())))
            # Paired nested subsets per draw. Calibration labels are all normal.
            rng = np.random.default_rng(340700 + ci*101 + seed)
            for repeat in range(args.repeats):
                order = rng.permutation(len(base['calibration_scores']))
                for n in [8,16,32,64]:
                    tau = normal_threshold(base['calibration_scores'][order[:n]])
                    pred = bs > tau
                    budget_rows.append(dict(category=cat, seed=seed, repeat=repeat, calibration_n=n,
                        threshold=tau, threshold_over_full64=tau/meta['threshold'],
                        image_auroc=auroc, test_fpr=float(pred[~y].mean()),
                        test_fnr=float((~pred[y]).mean())))
            if seed != 0:
                continue
            case_candidates = []
            for i, r in enumerate(records):
                case = dict(id=r['id'], category=cat, index=i, seed=0,
                    outcome=outcome(bool(y[i]), bool(bp[i])), label=int(y[i]),
                    score=float(bs[i]), threshold=meta['threshold'],
                    pixel_threshold=meta['pixel_threshold'],
                    score_ratio=float(bs[i]/meta['threshold']),
                    size_bin=size_bin(area[i]) if y[i] else 'Normal',
                    **diagnostic(r, base['maps'][i].astype(np.float32), meta['pixel_threshold']))
                for name, (_, values, metrics) in models.items():
                    case[name+'_score'] = float(values['scores'][i])
                    case[name+'_threshold'] = metrics['threshold']
                    case[name+'_outcome'] = outcome(bool(y[i]), bool(values['scores'][i]>metrics['threshold']))
                image_rows.append(case)
                case_candidates.append(case)
            for kind in ['TP','TN']:
                choices = [r for r in case_candidates if r['outcome']==kind]
                if choices:
                    choices.sort(key=lambda r: (abs(r['score_ratio']-1), r['id']))
                    selected.append(dict(choices[len(choices)//2], selection='Median absolute normalized decision margin within category/outcome'))
            # Preserve an auditable hard-error rule and obtain >=20 actual errors.
            for old in [r for r in old_catalog if r['category']==cat][:]:
                if sum(r['category']==cat and r['outcome'] in ['FP','FN'] for r in selected)>=2:
                    break
                chosen = next(r for r in case_candidates if r['id']==old['id'])
                selected.append(dict(chosen, selection='First two entries per category in the original balanced error catalog, which ranks within category/outcome by absolute decision margin'))
        print('ANALYZED', cat, flush=True)
    # Fill to at least 24 errors, preserving the original balanced catalog order.
    for old in old_catalog:
        if sum(r['outcome'] in ['FP','FN'] for r in selected)>=24:
            break
        if old['id'] in {r['id'] for r in selected}:
            continue
        chosen = next(r for r in image_rows if r['id']==old['id'])
        selected.append(dict(chosen, selection='Additional error from original deterministic catalog to reach 24 reviewed errors'))
    images = pd.DataFrame(image_rows)
    budgets = pd.DataFrame(budget_rows)
    methods = pd.DataFrame(method_rows)
    trans = pd.DataFrame(transitions)
    sizes = pd.DataFrame(size_rows)
    for name, frame in [('image_diagnostics',images),('calibration_draws',budgets),
                        ('method_metrics',methods),('paired_transitions',trans),('size_counts',sizes)]:
        frame.to_csv(OUT/(name+'.csv'), index=False)
    pd.DataFrame(runtime_rows, columns=[
        'category', 'seed', 'test_n', 'crop_feature_ms_per_image', 'crop_scoring_and_merge_ms_per_image', 'peak_gpu_mb',
    ]).to_csv(OUT/'crop_runtime.csv', index=False)
    # Only summarize complete 12/6-category x 3-reference-selection experiments.
    aggregates=[]
    for (scope, name), group in methods.groupby(['scope','method']):
        expected = 12 if scope=='all12' else 6
        if len(group)!=expected*3:
            continue
        means = group.groupby('seed').mean(numeric_only=True)
        row=dict(scope=scope,method=name,categories=expected,seeds=3)
        for metric in ['image_auroc','image_ap','pixel_auroc','pixel_ap','aupro_030','test_fpr','test_fnr']:
            row[metric+'_mean']=float(means[metric].mean())
            row[metric+'_std']=float(means[metric].std(ddof=1))
        aggregates.append(row)
    pd.DataFrame(aggregates).to_csv(OUT/'method_summary.csv',index=False)
    draw_means=budgets.groupby(['calibration_n','repeat'])[['test_fpr','test_fnr','threshold_over_full64']].mean()
    budget_summary=draw_means.groupby('calibration_n').agg(['mean','std'])
    budget_summary.to_csv(OUT/'calibration_summary.csv')
    size_pooled=sizes.groupby(['method','seed','size_bin'])[['count','detected']].sum().reset_index()
    size_pooled['recall']=size_pooled.detected/size_pooled['count']
    size_pooled.to_csv(OUT/'size_summary.csv',index=False)
    assert selected and len({r['id'] for r in selected})==len(selected)
    assert sum(r['outcome'] in ['FP','FN'] for r in selected)>=24
    for _, group in budgets.groupby(['category','seed']):
        assert group.image_auroc.nunique()==1
    dump(OUT/'cases.json',selected)
    dump(OUT/'analysis_protocol.json',dict(
        baseline='AnomalyDINO last layer; 8 references; reference selections 0,1,2',
        visual_cases='Selection 0; actual held-out predictions, all 12 categories',
        calibration_repeats=args.repeats, calibration_sizes=[8,16,32,64],
        resampling='Nested subsets without replacement within the existing 64 normals; fixed scores/bank/test set',
        uncertainty='Calibration-draw SD is not uncertainty on a new population; 64-image draw SD is zero by construction',
        quantile_limit='For n=8/16 the corrected 95th-percentile index exceeds n and the existing rule clips to the sample maximum; no exact 5% guarantee',
        test_labels='Evaluation, post-hoc case selection and defect-size stratification only; never inference or threshold fitting',
        size_bins='Area of GT defect / image at declared 256px evaluation; pooled recall per seed, then mean/SD across selections',
        display_maps='Archived FP16 maps; pixel diagnostics have rounding differences from FP32 headline metrics',
        paired_comparison='Each method uses its own normal-calibrated threshold; report rescued AND newly missed defects and false alarms',
        dataset='VisA, Zou et al. ECCV 2022, CC BY 4.0'))
    dump(OUT/'validation.json',dict(all_passed=True, unique_test_images=len(images),
        reference_selections=3, gallery_cases=len(selected),
        actual_error_cases=sum(r['outcome'] in ['FP','FN'] for r in selected),
        calibration_rows=len(budgets), auroc_constant_within_fixed_score_runs=True,
        matched_ids_and_references=True))
    print('READY', len(selected),'cases;',len(budgets),'calibration evaluations',flush=True)


if __name__=='__main__':
    main()

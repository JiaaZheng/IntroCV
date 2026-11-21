"""Audit matched Final interventions, scores, case evidence, and domain coverage."""
import hashlib
import json
from pathlib import Path
from html.parser import HTMLParser

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

from .common import ROOT, SSD, CATEGORIES, manifest, normal_threshold, dump
from .final_analysis import OUT, load


class Links(HTMLParser):
    def __init__(self):
        super().__init__();self.paths=[];self.cards=0
    def handle_starttag(self, tag, attrs):
        d=dict(attrs)
        if tag=='article':self.cards+=1
        for k in ['href','src']:
            if k in d and not d[k].startswith(('http:','https:','#','data:')):self.paths.append(d[k])


def main():
    verified=[]
    expected_runtime=[]
    for cat in CATEGORIES:
        m=manifest(cat)
        cal_ids={r['id'] for r in m['calibration']};test_ids={r['id'] for r in m['test']}
        assert len(cal_ids)==64 and not cal_ids&test_ids
        assert all(r['label']==0 for r in m['calibration'])
        for seed in range(3):
            _,baseline,_=load('baseline',cat,seed)
            arrays={}
            for method in ['crops','fixedbank','bankonly']:
                records,data,meta=load(method,cat,seed)
                assert [r['id'] for r in records]==[r['id'] for r in m['test']]
                refs=[r['id'] for r in m['reference_pool'][seed*8:(seed+1)*8]]
                assert meta['reference_ids']==refs and len(set(refs))==8
                assert not set(refs)&(cal_ids|test_ids)
                assert set(meta['calibration_ids'])==cal_ids
                assert data['maps'].shape==(len(records),256,256)
                assert data['calibration_scores'].shape==(64,)
                assert all(np.isfinite(a).all() for a in data.values())
                assert abs(meta['threshold']-normal_threshold(data['calibration_scores']))<1e-8
                y=np.asarray([r['label'] for r in records],bool)
                pred=data['scores']>meta['threshold']
                for key,value in [('image_auroc',roc_auc_score(y,data['scores'])),
                    ('image_ap',average_precision_score(y,data['scores'])),
                    ('test_fpr',pred[~y].mean()),('test_fnr',(~pred[y]).mean())]:
                    assert abs(meta[key]-value)<1e-8,(cat,seed,method,key)
                if method == 'crops':
                    expected_runtime.append({
                        'category': cat, 'seed': seed, 'test_n': len(records),
                        'crop_feature_ms_per_image': meta['crop_feature_ms_per_image'],
                        'crop_scoring_and_merge_ms_per_image': meta['crop_scoring_and_merge_ms_per_image'],
                        'peak_gpu_mb': meta['peak_gpu_mb'],
                    })
                arrays[method]=data['scores']
                verified.append(dict(category=cat,seed=seed,method=method,n=len(records)))
            assert np.all(arrays['crops']>=baseline['scores']-3e-6)
            assert np.all(arrays['fixedbank']>=arrays['crops']-3e-6)
            assert np.all(arrays['bankonly']<=baseline['scores']+3e-6)
    cases=json.loads((OUT/'case_manifest.json').read_text())
    notes=json.loads((OUT/'reviewed_notes.json').read_text())
    assert len(cases)==48 and len({r['id'] for r in cases})==48
    assert sum(r['outcome'] in ['FP','FN'] for r in cases)==24
    assert all(r['reviewed'] and r['id'] in notes for r in cases)
    assert set(r['category'] for r in cases)==set(CATEGORIES)
    parser=Links();parser.feed((OUT/'index.html').read_text())
    assert parser.cards==48
    for p in parser.paths:assert (OUT/p).exists(),p
    text=(OUT/'case_manifest.json').read_text()+(OUT/'index.html').read_text()
    for token in [str(ROOT), str(SSD), str(Path.home())]:
        assert token not in text,token
    budget=pd.read_csv(OUT/'calibration_draws.csv')
    assert len(budget)==28800
    assert budget.groupby(['category','seed']).image_auroc.nunique().max()==1
    diag=pd.read_csv(OUT/'image_diagnostics.csv')
    assert len(diag)==2162 and diag.id.nunique()==2162
    keys = ['category', 'seed']
    measured = pd.DataFrame(expected_runtime).set_index(keys).sort_index()
    published = pd.read_csv(OUT/'crop_runtime.csv').set_index(keys).sort_index()
    pd.testing.assert_frame_equal(measured, published, rtol=1e-12, atol=1e-12)
    domain=json.loads((ROOT/'results/domain_robustness/audit.json').read_text())
    assert domain['all_checks_passed'] and domain['verified_stress_runs']==72
    assert domain['newly_covered_configurations']==60
    original=pd.read_csv(ROOT/'results/all_runs.csv')
    identities=set(original[['method','category','shot','seed','corruption']].itertuples(index=False,name=None))
    assert len(identities)==456
    identities.update(('Final-crop-'+r['method'],r['category'],8,r['seed'],'clean') for r in verified)
    identities.update(('AnomalyDINO-last',r['category'],8,r['seed'],r['condition']) for r in domain['checked_runs'])
    assert len(identities)==624
    codefiles=['run_crop_study.py','run_crop_ablation.py','final_analysis.py','final_visuals.py','build_final_report.py','audit_final_study.py','domain_robustness.py','plot_inspection_pipeline.py','plot_model_architecture.py']
    extra=domain['newly_covered_configurations']
    dump(OUT/'final_study_audit.json',dict(all_checks_passed=True,original_model_runs=456,
        new_crop_model_runs=len(verified),new_domain_configurations=extra,
        domain_stress_evaluations=domain['verified_stress_runs'],
        new_model_runs=len(verified)+extra,total_model_runs=456+len(verified)+extra,
        checked_runs=verified,paired_score_monotonicity_checked=True,
        normal_only_calibration_and_disjoint_references=True,
        image_metrics_recomputed=True,pixel_metric_precision='FP32 headline metrics; archived FP16 maps for display',
        gallery_cases=48,visually_reviewed_errors=24,all_gallery_links_resolve=True,
        calibration_evaluations=len(budget),
        runtime_rows_verified=len(expected_runtime),
        code_sha256={f:hashlib.sha256((ROOT/'introcv'/f).read_bytes()).hexdigest() for f in codefiles},
        source_notice='VisA, Zou et al. ECCV 2022, CC BY 4.0'))
    print('FINAL AUDIT PASS:',len(verified),'crop runs;',domain['verified_stress_runs'],
          'domain stress runs; 48 cases; 24 reviewed errors;', len(expected_runtime), 'runtime records',flush=True)


if __name__=='__main__':main()

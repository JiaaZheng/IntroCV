"""Run the real demo on fixed benchmark examples and preserve its API outputs."""
import base64
import json
from pathlib import Path
from PIL import Image
import numpy as np
from .common import ROOT,SSD,manifest,dump,storage_path
from .demo import Inspector

def main():
    inspector=Inspector(); out=ROOT/'assets/demo'; out.mkdir(exist_ok=True)
    rows=[]
    for cat in ['cashew','candle','pcb1']:
        m=manifest(cat)
        saved=SSD/'runs/dino_last/clean'/cat/'8shot_seed0'
        original=json.loads((saved/'predictions.json').read_text())
        for label in [0,1]:
            i=next(i for i,r in enumerate(m['test']) if r['label']==label); r=m['test'][i]
            result=inspector.inspect(Image.open(storage_path(r['path'])),cat)
            stem=f'{cat}_{"anomaly" if label else "normal"}'
            for key in ['input','heatmap']:
                (out/f'{stem}_{key}.png').write_bytes(base64.b64decode(result.pop(key).split(',')[1]))
            error=abs(result['score']-original[i]['score'])
            assert error<1e-3,(cat,error)
            result.update(source_id=r['id'],ground_truth_label=label,benchmark_score_abs_error=error)
            dump(out/f'{stem}.json',result); rows.append(dict(stem=stem,**result))
    dump(out/'demo_manifest.json',rows)
    print('REAL DEMO OUTPUTS VERIFIED',len(rows))

if __name__=='__main__': main()

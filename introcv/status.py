"""Compact progress snapshot; does not interrupt any experiment."""
import json
from pathlib import Path
import subprocess
from collections import Counter
from .common import ROOT,SSD

counts=Counter()
for p in (SSD/'runs').glob('*/*/*/*/metrics.json'):
    counts[p.parts[-5]]+=1
print('Completed category/shot/seed evaluations:',sum(counts.values()))
for key,value in sorted(counts.items()): print(f'  {key}: {value}')
for p in sorted((SSD/'logs').glob('*.status.json')):
    r=json.loads(p.read_text())
    if r['state'] in ['running','failed']: print(p.name,r)
print(subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],text=True))
if (SSD/'logs/pipeline.exit').exists(): print('Pipeline exit:',(SSD/'logs/pipeline.exit').read_text().strip())

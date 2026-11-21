"""Resumable four-GPU scheduler; status files survive SSH disconnects.

Each worker has a disjoint category subset. Failures are recorded and make the
scheduler fail; completed metrics are skipped by all individual scripts.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from .common import ROOT, SSD, CATEGORIES, MANDATORY, dump

groups=[CATEGORIES[i::4] for i in range(4)]

def parallel(stage,commands):
    jobs=[]
    (SSD/'logs').mkdir(parents=True,exist_ok=True)
    for gpu,args in enumerate(commands):
        path=SSD/'logs'/f'{stage}_gpu{gpu}.log'; log=path.open('a')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',
                 MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',TORCH_HOME=str(SSD/'weights/torch'),
                 HF_HOME=str(SSD/'weights/huggingface'),MPLCONFIGDIR=str(SSD/'cache/matplotlib'/str(gpu)))
        command=[sys.executable, '-m', 'introcv.' + args[0].removesuffix('.py'), *args[1:]]
        proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        jobs.append((gpu,proc,log))
        dump(SSD/'logs'/f'{stage}_gpu{gpu}.status.json',{'stage':stage,'gpu':gpu,'pid':proc.pid,'command':command,'state':'running','started_unix':time.time()})
    failures=[]
    for gpu,proc,log in jobs:
        code=proc.wait(); log.close()
        dump(SSD/'logs'/f'{stage}_gpu{gpu}.status.json',{'stage':stage,'gpu':gpu,'exit_code':code,'state':'complete' if code==0 else 'failed','finished_unix':time.time()})
        if code: failures.append((gpu,code))
    if failures: raise RuntimeError(f'{stage} failed: {failures}; inspect logs/')

def main():
    stage=sys.argv[1]
    if stage=='extract':
        parallel(stage,[['extract_features.py','--categories',*cats] for cats in groups])
    elif stage=='dino':
        parallel(stage,[['run_dino.py','--categories',*cats] for cats in groups])
    elif stage in ['template','autoencoder']:
        parallel(stage,[['run_baselines.py','--method',stage,'--categories',*cats] for cats in groups])
    elif stage=='clip':
        parallel(stage,[['run_clip.py','--categories',*cats] for cats in groups])
    elif stage in ['multi','random25','coreset','nomask','norotation']:
        parallel(stage,[['run_dino.py','--variant',stage,'--shots','8','--categories',*cats] for cats in groups])
    elif stage.startswith('extract_'):
        corruption=stage.split('_',1)[1]
        parallel(stage,[['extract_features.py','--corruption',corruption,'--categories',*[x for x in cats if x in MANDATORY]] for cats in groups])
    elif stage.startswith('robust_'):
        corruption=stage.split('_',1)[1]
        parallel(stage,[['run_dino.py','--shots','8','--seeds','0','--corruption',corruption,'--categories',*[x for x in cats if x in MANDATORY]] for cats in groups])
    else: raise ValueError(stage)

if __name__=='__main__': main()

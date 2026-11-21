"""Controlled single-process retrieval timing after all parallel jobs finish."""
import time
import numpy as np
import torch
from .common import ROOT,SSD,CATEGORIES,dump
from .run_dino import Memory

def main():
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32=False
    rows=[]
    for cat in CATEGORIES:
        base=SSD/'cache/dinov2/clean'/cat
        ref=np.load(base/'reference_last.npy',mmap_mode='r')[:64].reshape(-1,384)
        queries=np.load(base/'test_last.npy',mmap_mode='r')[:16]
        for variant,fraction,selection in [('full',1.,'random'),('random25',.25,'random'),('coreset',.05,'coreset')]:
            torch.cuda.reset_peak_memory_stats(); bank=Memory(ref,fraction,selection,0)
            for f in queries[:2]: bank.search(f)
            samples=[]
            for f in queries:
                t=time.perf_counter(); bank.search(f); torch.cuda.synchronize(); samples.append((time.perf_counter()-t)*1000)
            rows.append({'category':cat,'variant':variant,'bank_vectors':len(bank.bank),
                         'bank_mb':bank.bank.numel()*4/1024**2,'memory_setup_s':bank.setup_s,
                         'search_ms_mean':float(np.mean(samples)),'search_ms_p95':float(np.quantile(samples,.95)),
                         'peak_gpu_mb':torch.cuda.max_memory_allocated()/1024**2,'query_images':len(queries),
                         'protocol':'single process, GPU 0, 8-shot seed 0, warmup 2 images, FP32, all 1024 patches, no PCA/feature extraction included'})
            print(cat,variant,rows[-1]['search_ms_mean'],flush=True); del bank
    dump(ROOT/'results/isolated_efficiency.json',rows)

if __name__=='__main__': main()

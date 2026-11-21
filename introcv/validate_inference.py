"""Check optimized inference against the actual upstream implementation."""
import json
import sys
import numpy as np
import torch
import faiss
from .common import ROOT,SSD,manifest,read_rgb,dump
from .extract_features import OfflineDINO
from .run_dino import Memory,foreground

def main():
    model=OfflineDINO('dinov2_vits14','cuda',448)
    m=manifest('candle'); im=read_rgb(m['test'][0]['path']); x,grid=model.prepare_image(im)
    upstream=model.extract_features(x)
    with torch.inference_mode(): optimized=model.model.get_intermediate_layers(x[None].cuda(),n=[3,7,11])[-1][0].cpu().numpy()
    feature_error=float(np.abs(upstream-optimized).max()); assert feature_error<1e-4
    a=upstream[:200]; bank=upstream[200:]
    index=faiss.IndexFlatL2(bank.shape[1]); normalized=bank.copy(); faiss.normalize_L2(normalized); index.add(normalized)
    q=a.copy(); faiss.normalize_L2(q); d,_=index.search(q,1)
    memory=Memory(bank); torch_distance=memory.search(a)
    search_error=float(np.abs(torch_distance-d[:,0]/2).max()); assert search_error<1e-5
    assert foreground(upstream).shape==(1024,)
    dump(ROOT/'results/inference_validation.json',{'upstream_batched_feature_max_abs_error':feature_error,
        'torch_vs_faiss_cosine_distance_max_abs_error':search_error,'patch_grid':list(grid),
        'backbone_frozen':all(not p.requires_grad for p in model.model.parameters()),
        'note':'FP32, TF32 disabled; same image geometry; compares actual upstream symbols, not a duplicate implementation.'})
    print('INFERENCE VALIDATION PASSED',feature_error,search_error)

if __name__=='__main__': main()

"""Validate batched image scores against upstream single-image arithmetic."""
import sys
import numpy as np
import torch
from torch.nn import functional as F
from .common import ROOT,SSD,manifest,dump
from .run_clip import load_model,Images

def main():
    model,text=load_model(); records=manifest('cashew')['test'][:6]
    dataset=Images(records); x=torch.stack([dataset[i] for i in range(len(dataset))]).cuda()
    def score(tensor,official=False):
        with torch.inference_mode():
            image,_=model.encode_image(tensor,[24],DPAM_layer=20)
            image=F.normalize(image.float(),dim=-1)
            if official:
                # Exact expression in upstream test.py; only called at batch size 1.
                return ((image@text.permute(0,2,1))/.07).softmax(-1)[:,0,1]
            return ((image@text[0].T)/.07).softmax(-1)[:,1]
    batch=score(x).cpu().numpy()
    single=np.concatenate([score(im[None],True).cpu().numpy() for im in x])
    # GPU kernels change their accumulation order with batch shape. Check scores
    # to 0.1 percentage point rather than requiring a bitwise-equivalent GEMM.
    error=float(np.abs(batch-single).max()); assert error<1e-3,error
    saved=np.load(SSD/'runs/anomalyclip/clean/cashew/0shot_seed0/predictions.npz')['scores'][:len(records)]
    saved_error=float(np.abs(batch-saved).max()); assert saved_error<1e-3,saved_error
    dump(ROOT/'results/clip_validation.json',{'official_single_vs_batched_max_abs_score_error':error,
        'saved_results_vs_reinference_max_abs_error':saved_error,'images_checked':len(records),
        'checkpoint_training_data':'MVTec AD','test_category':'cashew','input_size':448,
        'score_tolerance':1e-3,'checked_batch_scores':batch.tolist(),'official_single_scores':single.tolist(),
        'note':'Exact upstream test.py image-score expression at batch size 1. Tolerance allows FP32 GPU kernel accumulation differences across batch shapes; no hyperparameter changes.'})
    print('CLIP INFERENCE VALIDATION PASSED',error,saved_error)

if __name__=='__main__': main()

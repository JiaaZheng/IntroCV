"""Official released AnomalyCLIP inference, calibrated with target normals only.

Use the MVTec-trained checkpoint designated for VisA; never the VisA-trained
checkpoint on VisA. Geometric preprocessing is shared with every other method.
"""
import argparse
import sys
import time
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from scipy.ndimage import gaussian_filter
from .common import ROOT, SSD, CATEGORIES, manifest, read_rgb, save_run, EVAL_SIZE
sys.path.insert(0,str(ROOT/'vendor/AnomalyCLIP'))
import AnomalyCLIP_lib
from prompt_ensemble import AnomalyCLIP_PromptLearner

class Images(Dataset):
    def __init__(self,records):
        self.records=records
        self.transform=transforms.Compose([transforms.ToTensor(),
            transforms.Normalize((.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))])
    def __len__(self): return len(self.records)
    def __getitem__(self,i): return self.transform(read_rgb(self.records[i]['path']))

def load_model():
    ready=SSD/'weights/clip/.verified'
    started=time.time()
    while not ready.exists():
        if time.time()-started>1800: raise TimeoutError('Verified CLIP base weights are not ready')
        print('Waiting for checksum-verified CLIP weights...',flush=True); time.sleep(10)
    params={'Prompt_length':12,'learnabel_text_embedding_depth':9,'learnabel_text_embedding_length':4}
    model,_=AnomalyCLIP_lib.load(str(SSD/'weights/clip/ViT-L-14-336px.pt'),device='cpu',design_details=params)
    model.eval(); prompt=AnomalyCLIP_PromptLearner(model,params)
    weight=SSD/'weights/AnomalyCLIP/9_12_4_multiscale_visa/epoch_15.pth'
    checkpoint=torch.load(weight,map_location='cpu',weights_only=True)
    prompt.load_state_dict(checkpoint['prompt_learner']); prompt.cuda(); model.cuda()
    model.requires_grad_(False); prompt.requires_grad_(False)
    model.visual.DAPM_replace(DPAM_layer=20)
    with torch.no_grad():
        prompts,tokens,compound=prompt(cls_id=None)
        text=model.encode_text_learn(prompts,tokens,compound).float()
        text=torch.stack(torch.chunk(text,dim=0,chunks=2),dim=1)
        text=F.normalize(text,dim=-1)
    return model,text

def main():
    p=argparse.ArgumentParser(); p.add_argument('--categories',nargs='+',default=CATEGORIES)
    p.add_argument('--batch-size',type=int,default=6); args=p.parse_args()
    torch.set_num_threads(4); torch.manual_seed(3407); model,text=load_model()
    for cat in args.categories:
        out=SSD/'runs/anomalyclip/clean'/cat/'0shot_seed0'
        if (out/'metrics.json').exists(): continue
        m=manifest(cat); torch.cuda.reset_peak_memory_stats()
        def predict(records):
            dl=DataLoader(Images(records),batch_size=args.batch_size,num_workers=4,pin_memory=True)
            scores=[]; maps=[]; torch.cuda.synchronize(); t=time.perf_counter()
            with torch.inference_mode():
                for image in dl:
                    image_features,patch_features=model.encode_image(image.cuda(),[24],DPAM_layer=20)
                    image_features=F.normalize(image_features.float(),dim=-1)
                    probs=((image_features@text[0].T)/.07).softmax(-1)
                    scores.extend(probs[:,1].cpu().numpy())
                    patch=F.normalize(patch_features[0].float(),dim=-1)
                    sim,_=AnomalyCLIP_lib.compute_similarity(patch,text[0])
                    sm=AnomalyCLIP_lib.get_similarity_map(sim[:,1:,:],448)
                    am=((sm[...,1]+1-sm[...,0])/2).cpu().numpy()
                    maps.extend([cv2.resize(gaussian_filter(a,4),(EVAL_SIZE,EVAL_SIZE)) for a in am])
            torch.cuda.synchronize()
            return np.array(scores),np.array(maps),time.perf_counter()-t
        c,cm,_=predict(m['calibration']); s,am,t=predict(m['test'])
        save_run(out,m['test'],s,am,c,cm,{'method':'AnomalyCLIP','category':cat,'shot':0,'seed':0,
                 'corruption':'clean','inference_ms_per_image':t/len(s)*1000,
                 'peak_gpu_mb':torch.cuda.max_memory_allocated()/1024**2,'checkpoint_training_data':'MVTec AD',
                 'checkpoint':'9_12_4_multiscale_visa/epoch_15.pth','feature_layers_1based':[24],
                 'geometry_adaptation':'square 448 input; 256 evaluation; same geometric preprocessing as DINO'})

if __name__=='__main__': main()

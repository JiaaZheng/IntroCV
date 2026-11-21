"""Normal-only template/ECC and convolutional autoencoder baselines."""
import argparse
import fcntl
import time
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .common import ROOT, SSD, CATEGORIES, manifest, read_rgb, save_run, tail_score, INPUT_SIZE, EVAL_SIZE

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        channels=[3,16,32,64,96]
        enc=[]; dec=[]
        for a,b in zip(channels[:-1],channels[1:]): enc += [nn.Conv2d(a,b,4,2,1),nn.ReLU()]
        for a,b in zip(channels[:0:-1],channels[-2::-1]):
            dec += [nn.ConvTranspose2d(a,b,4,2,1),nn.ReLU() if b!=3 else nn.Sigmoid()]
        self.net=nn.Sequential(*enc,*dec)
    def forward(self,x): return self.net(x)

def tensor(images):
    return torch.tensor(np.stack(images).transpose(0,3,1,2),dtype=torch.float32,device='cuda')/255

def template_map(image, references):
    thumb=cv2.resize(image,(32,32)).astype(np.float32)
    idx=int(np.argmin([np.mean((cv2.resize(r,(32,32)).astype(np.float32)-thumb)**2) for r in references]))
    reference=references[idx]
    a=cv2.cvtColor(cv2.resize(image,(128,128)),cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    b=cv2.cvtColor(cv2.resize(reference,(128,128)),cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    warp=np.eye(2,3,dtype=np.float32)
    try:
        _,warp=cv2.findTransformECC(a,b,warp,cv2.MOTION_EUCLIDEAN,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,1e-4),None,5)
        warp[:,2]*=INPUT_SIZE/128
        reference=cv2.warpAffine(reference,warp,(INPUT_SIZE,INPUT_SIZE),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT)
    except cv2.error: pass
    x,y=image.astype(np.float32)/255,reference.astype(np.float32)/255
    diff=np.mean(np.abs(x-y),axis=-1)
    # Local SSIM difference is less sensitive to uniform offsets than raw RGB difference.
    x=x.mean(-1); y=y.mean(-1)
    mx=cv2.GaussianBlur(x,(11,11),1.5); my=cv2.GaussianBlur(y,(11,11),1.5)
    vx=cv2.GaussianBlur(x*x,(11,11),1.5)-mx*mx; vy=cv2.GaussianBlur(y*y,(11,11),1.5)-my*my
    cov=cv2.GaussianBlur(x*y,(11,11),1.5)-mx*my
    ssim=((2*mx*my+.01**2)*(2*cov+.03**2))/((mx*mx+my*my+.01**2)*(vx+vy+.03**2))
    am=cv2.GaussianBlur(.5*diff+.25*(1-ssim),(0,0),4)
    return cv2.resize(am,(EVAL_SIZE,EVAL_SIZE),interpolation=cv2.INTER_LINEAR)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--categories',nargs='+',default=CATEGORIES)
    p.add_argument('--method',choices=['template','autoencoder'],required=True); p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--steps',type=int,default=300); p.add_argument('--corruption',default='clean'); args=p.parse_args()
    lockdir=SSD/'runs/.locks'; lockdir.mkdir(exist_ok=True,parents=True)
    lock=(lockdir/f'{args.method}_{"_".join(args.categories)}.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    torch.set_num_threads(4); cv2.setNumThreads(2)
    for cat in args.categories:
        m=manifest(cat)
        for seed in args.seeds:
            shot=8; out=SSD/'runs'/args.method/args.corruption/cat/f'{shot}shot_seed{seed}'
            if (out/'metrics.json').exists(): continue
            torch.manual_seed(3407+seed); np.random.seed(3407+seed)
            references=[read_rgb(r['path']) for r in m['reference_pool'][seed*shot:(seed+1)*shot]]
            t=time.perf_counter(); torch.cuda.reset_peak_memory_stats(); loss=None
            if args.method=='autoencoder':
                net=Autoencoder().cuda(); optim=torch.optim.Adam(net.parameters(),lr=.001)
                bank=tensor(references); net.train()
                for step in range(args.steps):
                    idx=torch.randint(len(bank),(8,),device='cuda'); x=bank[idx]
                    if step%2: x=x.flip(-1)
                    if step%3==0: x=x.flip(-2)
                    recon=net(x); loss=F.mse_loss(recon,x)
                    optim.zero_grad(set_to_none=True); loss.backward(); optim.step()
                    if step%100==0: print(cat,seed,'train',step,float(loss.detach()),flush=True)
                net.eval(); torch.cuda.synchronize()
                wd=SSD/'weights/autoencoder'; wd.mkdir(parents=True,exist_ok=True)
                torch.save(net.state_dict(),wd/f'{cat}_8shot_seed{seed}.pth')
            setup=time.perf_counter()-t
            def predict(records,corruption='clean'):
                images=[read_rgb(r['path'],corruption) for r in records]
                t=time.perf_counter(); maps=[]
                if args.method=='template': maps=[template_map(im,references) for im in images]
                else:
                    with torch.inference_mode():
                        for j in range(0,len(images),12):
                            x=tensor(images[j:j+12]); am=(net(x)-x).abs().mean(1).cpu().numpy()
                            maps.extend([cv2.resize(cv2.GaussianBlur(a,(0,0),4),(EVAL_SIZE,EVAL_SIZE)) for a in am])
                    torch.cuda.synchronize()
                return np.array([tail_score(a) for a in maps]),np.array(maps),time.perf_counter()-t
            c,cm,_=predict(m['calibration']); s,am,elapsed=predict(m['test'],args.corruption)
            metadata={'method':args.method,'category':cat,'shot':8,'seed':seed,'corruption':args.corruption,
                      'reference_ids':[r['id'] for r in m['reference_pool'][seed*8:(seed+1)*8]],
                      'setup_s':setup,'inference_ms_per_image':elapsed/len(s)*1000,
                      'peak_gpu_mb':torch.cuda.max_memory_allocated()/1024**2,
                      'training_steps':args.steps if args.method=='autoencoder' else 0,
                      'training_loss_final':float(loss.detach()) if loss is not None else None,
                      'model_parameters':sum(p.numel() for p in net.parameters()) if args.method=='autoencoder' else 0}
            save_run(out,m['test'],s,am,c,cm,metadata)

if __name__=='__main__': main()

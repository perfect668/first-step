"""Sanity checks and timed dry run. No validation or comparison labels."""
import time, argparse
from common8 import *
from model8 import Dino,Cloth,to_bed,normal,pack_target,NV,NP
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend,sdpa_kernel

def run(steps,batch):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    assert torch.cuda.is_available()
    name=torch.cuda.get_device_name()
    dev='cuda'
    mem=torch.cuda.get_device_properties(dev).total_memory
    print(name,torch.__version__,torch.version.cuda,round(mem/2**30,2),'GiB',flush=True)
    cal=read(R/'calibration.json')
    t=np.array(cal['T_bed_optical'])
    T=torch.tensor(t,dtype=torch.float32,device=dev)
    # 32 training observations, avoiding a stationary opening prefix.
    ii=np.r_[0,75,106,138,166,200,220,250,267,310,456,510,547,562,583,601,620,642,659,758,
             [280,330,350,377,399,410,488,492,526,597,670,732]]
    assert len(ii)==32 and np.max(ii)<759
    truth=np.load(R/'truth.npy','r')[ii]
    rgb=np.load(C/'rgb.npy','r')[ii]
    assert rgb.std()>20
    y=torch.tensor(pack_target(truth,np.linalg.inv(t)),device=dev)
    q=torch.tensor(truth,device=dev)
    back=float((to_bed(y,T)-q).abs().max())
    assert back<5e-7
    x=normal(torch.tensor(rgb,device=dev))
    frozen=Dino(DINO).to(dev)
    rest=load(A/'mesh.npz')['rest']
    model=Cloth(rest).to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4,fused=True)
    assert not any(z.requires_grad for z in frozen.parameters())
    with torch.autocast(dev,torch.bfloat16):
        z=frozen(x)
    print('patches',z.shape,z.dtype,'sd',z.std().item(),flush=True)
    assert list(z.shape)==[32,784,384] and z.std()>.01
    def bench():
        fake=Cloth(rest).to(dev)
        adam=torch.optim.AdamW(fake.parameters(),lr=3e-4,fused=True)
        invalid=torch.rand((batch,784),device=dev)<.04
        epoch=[]
        for mask in [None,invalid]:
            torch.cuda.reset_peak_memory_stats()
            dt=[]
            for i in range(9):
                torch.cuda.synchronize()
                a=time.perf_counter()
                adam.zero_grad(set_to_none=True)
                with torch.autocast(dev,torch.bfloat16):
                    features=frozen(x[:batch])
                    with sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION]):
                        out=fake(features,mask)
                    loss=F.smooth_l1_loss(out,y[:batch],beta=1.)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(fake.parameters(),1.)
                adam.step()
                torch.cuda.synchronize()
                dt.append(time.perf_counter()-a)
            result=dict(micro=batch,mask=mask is not None,ms=np.median(dt[2:])*1000,
                images_sec=batch/np.mean(dt[2:]),peak_GiB=torch.cuda.max_memory_allocated()/2**30)
            print('BENCH',result,flush=True)
            epoch.append(result)
        return epoch
    times=bench()
    torch.cuda.empty_cache()
    begin=time.perf_counter()
    curve=[]
    for i in range(steps+1):
        if i in (0,1,5,10,25) or i%50==0 or i==steps:
            model.eval()
            with torch.no_grad(),torch.autocast(dev,torch.bfloat16):
                out=model(z)
            err=(to_bed(out,T)-q).norm(dim=-1)*1000
            row=dict(step=i,smooth_l1=float(F.smooth_l1_loss(out,y)),mean_mm=err.mean().item(),
                p95_mm=torch.quantile(err,.95).item(),elapsed_s=time.perf_counter()-begin)
            print('OVERFIT',row,flush=True)
            curve.append(row)
        if i==steps:break
        model.train()
        opt.zero_grad(set_to_none=True)
        for b in range(0,len(x),batch):
            with torch.autocast(dev,torch.bfloat16):
                out=model(z[b:b+batch])
                loss=F.smooth_l1_loss(out,y[b:b+batch],beta=1.)
            (loss*batch/len(x)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    result=dict(device=name,pytorch=torch.__version__,cuda=torch.version.cuda,roundtrip_m=back,
            trainable=sum(p.numel() for p in model.parameters()),frozen=sum(p.numel() for p in frozen.parameters()),
            episode='teacher/tr00',rows=ii,ticks=1440+5*ii,steps=steps,curve=curve,bench=times)
    dump(A/'pilot.json',result)
    table(A/'overfit.csv',curve)
    assert curve[-1]['mean_mm']<curve[0]['mean_mm']*.12 and curve[-1]['smooth_l1']<curve[0]['smooth_l1']*.03
    print('PILOT_OK',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=400)
    p.add_argument('--batch',type=int,choices=[4,8,16,32],default=32)
    args=p.parse_args()
    run(args.steps,args.batch)

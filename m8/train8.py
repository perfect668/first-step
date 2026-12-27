"""Train only the visual fusion and decoder. No comparison clip is opened."""
import argparse, os, time, random, math, sys
from datetime import datetime, timezone
from functools import partial
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader
from torch.nn.attention import SDPBackend,sdpa_kernel
from common8 import *
from model8 import Cloth,Dino,normal,pack_target,to_bed,SCALE,DINO_SHA
from augment8 import augment, preview
from sampling8 import order

BATCH=32
EPOCHS=50
BASE_LR=3.e-4
SOURCES=['common8.py','model8.py','input8.py','audit8.py','sampling8.py','decode8.py','train8.py','augment8.py']
DEVICE='cuda'

def stamp():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

def autocast():
    return torch.autocast('cuda',dtype=torch.bfloat16)

def save(state,path):
    tmp=path.with_suffix('.tmp')
    torch.save(state,tmp)
    tmp.replace(path)

def lr_at(k,total,warm):
    if k<warm:return BASE_LR*(k+1)/warm
    u=(k-warm)/max(1,total-warm-1)
    return BASE_LR*(.01+.99*(1.+math.cos(math.pi*u))*.5)

class Observations(Dataset):
    def __init__(self,pixels,centre):
        self.im=pixels
        self.centre=centre
    def __getitem__(self,item):
        i,seed=item
        rgb,bad,info=augment(self.im[i],self.centre[i],np.random.default_rng(seed))
        return rgb,bad,i,info

class Picks:
    def __init__(self,w):
        self.w=w
        self.epoch=0
    def __len__(self):return math.ceil(np.count_nonzero(self.w)/BATCH)
    def __iter__(self):
        ix=order(self.w,self.epoch)
        for n in range(len(self)):
            k=n*BATCH
            yield [(int(i),int(SEED+self.epoch*1000000+k+j)) for j,i in enumerate(ix[k:k+BATCH])]

def validation_tokens(dino,pixels,first,n):
    # No stochastic transforms in validation. This is the only feature cache.
    z=torch.empty((n,784,384),device=DEVICE,dtype=torch.bfloat16)
    for i in range(0,n,BATCH):
        sl=slice(first+i,first+min(i+BATCH,n))
        rgb=torch.tensor(pixels[sl],device=DEVICE)
        with autocast():
            z[i:i+len(rgb)]=dino(normal(rgb))
    torch.cuda.synchronize()
    return z

@torch.no_grad()
def validate(est,z,q,T,rr,offset):
    est.eval()
    err=[]
    for i in range(0,len(z),BATCH):
        with autocast():
            out=est(z[i:i+BATCH])
        err.append(1000*(to_bed(out,T)-q[i:i+len(out)]).norm(dim=-1))
    e=torch.cat(err,0)
    per=e.mean(1).cpu().numpy()
    hand=e[:,torch.arange(0,1891,31,device=e.device)].mean(1).cpu().numpy()
    sums={}
    for key,val in [('mean',per),('near',hand)]:
        agg=defaultdict(list)
        for r in rr:
            v=r['start']-offset
            agg[r['scene']].append(float(val[v:v+r['n']].mean()))
        assert sum(len(x) for x in agg.values())==35
        scene=[float(np.mean(agg[s])) for s in sorted(agg)]
        sums[key+'_mm']=float(np.mean(scene))
        if key=='mean':sums.update({s+'_mm':m for s,m in zip(sorted(agg),scene)})
    return sums

def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    begin=time.perf_counter()
    assert (A/'checks.csv').is_file() and len(rows(A/'checks.csv'))==19
    pilot=read(A/'pilot.json')
    assert pilot['curve'][-1]['mean_mm'] < pilot['curve'][0]['mean_mm']*.12
    assert sha(DINO)==DINO_SHA and sha(POLICY)==POLICY_SHA and not (A/'freeze.json').exists()
    stats=read(A/'data.json')
    rr=read(R/'episodes.json')
    train_n=stats['split']['train']['frames']
    val_n=stats['split']['validation']['frames']
    vrr=[r for r in rr if r['pool']=='validation']
    assert train_n==55681 and val_n==25634 and vrr[0]['start']==train_n
    assert all(r['pool']=='train' for r in rr if r['start']<train_n)
    assert 'validation' in read(C/'cache.json')['ready']
    pixels=cached('train')[:train_n+val_n]
    truth=np.load(R/'truth.npy','r')[:len(pixels)]
    weights=load(R/'train_weights.npz')
    sam=Picks(weights['w'])
    assert len(sam.w)==train_n and len(sam)==1541
    preview(pixels[547],weights['centre'][547],A/'augment.jpg',SEED)
    loader=DataLoader(Observations(pixels[:train_n],weights['centre']),batch_sampler=sam,
        num_workers=args.workers,pin_memory=True,prefetch_factor=2,persistent_workers=True,
        generator=torch.Generator().manual_seed(SEED+77))
    cfg=read(R/'calibration.json')
    t=np.array(cfg['T_bed_optical'],dtype='f')
    T=torch.tensor(t,device=DEVICE)
    qval=torch.tensor(truth[train_n:],device=DEVICE)
    target=torch.tensor(pack_target(truth[:train_n],np.linalg.inv(t.astype(float))),device=DEVICE)
    dino=Dino(DINO).to(DEVICE)
    model=Cloth(load(A/'mesh.npz')['rest']).to(DEVICE)
    optim=torch.optim.AdamW(model.parameters(),lr=BASE_LR,weight_decay=1.e-4,fused=True)
    wd=R/'weights'
    job=R/('trial' if args.short else 'learn')
    job.mkdir(exist_ok=True)
    start_epoch=0
    best=1.e9
    curve=[]
    nsteps=len(sam)
    total=nsteps*EPOCHS
    warm=3*nsteps
    code={n:sha(E/n) for n in SOURCES}
    inputs=dict(mean=sha(A/'mean_bed.npy'),mesh=sha(A/'mesh.npz'),pick=sha(R/'train_weights.npz'),
                dino=sha(DINO),labels=sha(R/'dataset.npz'),calibration=sha(R/'calibration.json'))
    if args.resume:
        last=torch.load(job/'resume.pt',weights_only=True,map_location='cpu')
        assert last['code']==code and last['inputs']==inputs
        model.load_state_dict(last['state'])
        optim.load_state_dict(last['optim'])
        torch.cuda.set_rng_state(last['cuda'])
        torch.set_rng_state(last['rng'])
        start_epoch=last['epoch']
        curve=last['curve']
        best=min(r['mean_mm'] for r in curve)
    elif (job/'resume.pt').exists():raise RuntimeError('Use --resume, or select a clean result root')
    config=dict(seed=SEED,epochs=EPOCHS,optimizer='AdamW',lr=BASE_LR,min_lr=BASE_LR*.01,
        warmup=warm,clip=1.,decay=.0001,batch=BATCH,steps=total,steps_epoch=nsteps,
        units_per_m=1/SCALE,beta=1.,train_frames=train_n,validation_frames=val_n,
        model=sum(p.numel() for p in model.parameters()),frozen=sum(p.numel() for p in dino.parameters()),
        workers=args.workers,code=code,inputs=inputs,device=torch.cuda.get_device_name(),
        pytorch=str(torch.__version__),python=sys.version,cuda=torch.version.cuda,numpy=np.__version__,
        mixed='bfloat16',criterion='validation scene-macro MPVE in mm; earliest minimum',start=stamp())
    print('START',stamp(),config['model'],config['frozen'],start_epoch,flush=True)
    if not args.short and not args.resume:
        dump(A/'training.json',config)
    if not args.short:
        z=validation_tokens(dino,pixels,train_n,val_n)
        print('VALIDATION_READY',stamp(),len(z),round(time.perf_counter()-begin,2),flush=True)
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(start_epoch,EPOCHS):
        sam.epoch=epoch
        model.train()
        total_loss=torch.zeros(3,device=DEVICE,dtype=torch.float64)
        augcounts=np.zeros(7,dtype='i8')
        ep0=time.perf_counter()
        for step,(img,invalid,idx,flags) in enumerate(loader):
            augcounts+=flags.sum(0).numpy()
            x=normal(img.to(DEVICE,non_blocking=True))
            bad=invalid.to(DEVICE,non_blocking=True)
            y=target[idx.to(DEVICE,non_blocking=True)]
            learn_rate=lr_at(epoch*nsteps+step,total,warm)
            optim.param_groups[0]['lr']=learn_rate
            optim.zero_grad(set_to_none=True)
            with autocast():
                feats=dino(x)
                with sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION]):
                    out=model(feats,bad)
                loss=F.smooth_l1_loss(out,y,beta=1.,reduction='mean')
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optim.step()
            with torch.no_grad():
                total_loss+=torch.stack([loss,(out-y).norm(dim=-1).mean()*1000*SCALE,grad])
            s=step+1
            if s in (1,10,50) or s%200==0 or s==nsteps:
                xloss=total_loss.cpu().numpy()/s
                if not np.isfinite(xloss).all():raise FloatingPointError((epoch,s))
                wall=time.perf_counter()-ep0
                print(stamp(),'epoch',epoch+1,'step',s,'smooth',round(xloss[0],7),
                    'mm',round(xloss[1],3),'img/s',round(s*BATCH/wall,2),
                    'peakGB',round(torch.cuda.max_memory_allocated()/1e9,1),flush=True)
            if args.short and s>=args.short:
                print('BENCH_DONE',s,augcounts.tolist(),flush=True)
                return
        assert s==nsteps
        train_elapsed=time.perf_counter()-ep0
        start_val=time.perf_counter()
        scores=validate(model,z,qval,T,vrr,train_n)
        val_elapsed=time.perf_counter()-start_val
        assert all(math.isfinite(v) for v in scores.values())
        row=dict(epoch=epoch+1,steps=(epoch+1)*nsteps,lr=learn_rate,loss=float(xloss[0]),
            train_mm=float(xloss[1]),grad_norm=float(xloss[2]),**scores,train_s=train_elapsed,val_s=val_elapsed,
            time=stamp(),peak_GiB=torch.cuda.max_memory_allocated()/2**30,
            **dict(zip(('grayscale','light','erase','occlude','mask_trial','masked','tokens'),map(int,augcounts))))
        state=dict(epoch=epoch+1,state=model.state_dict(),inputs=inputs,code=code)
        ckpt=job/f'e{epoch+1:02d}.pt'
        save(state,ckpt)
        row['sha256']=sha(ckpt)
        if scores['mean_mm']<best:
            best=scores['mean_mm']
            tmp=wd/'best.tmp'
            tmp.write_bytes(ckpt.read_bytes())
            tmp.replace(wd/'visual.pt')
            dump(A/'best.json',row)
        curve.append(row)
        save(dict(**state,optim=optim.state_dict(),cuda=torch.cuda.get_rng_state(),
                  rng=torch.get_rng_state(),curve=curve),job/'resume.pt')
        table(A/'learning.csv',curve)
        print('VALID',row['epoch'],round(row['mean_mm'],4),'near',round(row['near_mm'],3),'best',round(best,4),
              'sec',round(row['train_s']+row['val_s'],2),flush=True)
    assert sha(wd/'visual.pt')==read(A/'best.json')['sha256']
    dump(A/'trained.json',dict(end=stamp(),best=read(A/'best.json'),steps=total,epochs=EPOCHS,
        train_s=sum(r['train_s'] for r in curve),validation_s=sum(r['val_s'] for r in curve),
        peak_GiB=max(r['peak_GiB'] for r in curve),last_session_s=time.perf_counter()-begin))
    print('TRAINING_OK',stamp(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--short',type=int,default=0,help='dry run this many updates without saving weights')
    train(p.parse_args())

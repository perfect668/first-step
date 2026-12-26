"""CUDA training only. Simulation reads exactly the exported NumPy weights."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import argparse
from pathlib import Path
import sys,time
import torch
from torch import nn
import numpy as np
from common7 import BASE,HERE,REMOVE,RETURN,STAGES,read,dump,sha,root,scenes,table,digest
from features7 import IDS,XYZ,SCALE_MM,normalization,normalize,forward
from data7 import combine


def report(dataset,weights,step,split):
    y = dataset['y'].astype(float)
    out = forward(dataset['x'],weights)
    err = np.linalg.norm(out-y,axis=1)*1000.
    rows = []
    for phase in ['all','remove','cover',*STAGES]:
        selected = {'all':STAGES,'remove':REMOVE,'cover':RETURN}.get(phase,(phase,))
        sub = err[np.isin(dataset['phase'],selected)]
        if not len(sub):
            continue
        rows.append(dict(step=step,split=split,phase=phase,n=len(sub),mean_mm=float(sub.mean()),
            median_mm=float(np.median(sub)),p95_mm=float(np.percentile(sub,95)),max_mm=float(sub.max())))
    return rows


def train(a):
    o = root()
    dst = o/'training'/a.name
    dst.mkdir(parents=True,exist_ok=False)
    if a.pilot:
        keys,valid = ['tr00'],[]
    else:
        keys = read(o/'dataset.json')['train']
        valid = [r['id'] for r in scenes() if r['split']=='validation']
    records = [o/'teacher'/k for k in keys]
    for prior in a.dagger:
        records.extend(o/'imitation'/prior/k for k in keys)
    man,t = combine(records,'train')
    sets = {'train':t}
    test = []
    if valid:
        test,sets['validation'] = combine([o/'teacher'/k for k in valid],'validation')
        assert not {r['s0'] for r in man}&{r['s0'] for r in test}
    cfg = normalization(t['x'],a.blind,a.cloth)
    cfg.update(ids=IDS,blind=np.array(a.blind),scale_mm=np.array(SCALE_MM))
    np.savez_compressed(dst/'order.npz',**{k:t[k] for k in ('case','tick','phase','source')})
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(a.seed)
    x = torch.from_numpy(normalize(t['x'],cfg)).cuda()
    target = torch.from_numpy((t['y']*(1000./SCALE_MM)).astype('f')).cuda()
    network = nn.Sequential(nn.Linear(x.shape[1],512),nn.SiLU(),nn.Linear(512,256),nn.SiLU(),
                            nn.Linear(256,128),nn.SiLU(),nn.Linear(128,3)).cuda()
    def pack():
        data = cfg.copy()
        for i,layer in enumerate(network[::2]):
            data['w'+str(i)] = layer.weight.detach().cpu().numpy().T.copy()
            data['b'+str(i)] = layer.bias.detach().cpu().numpy().copy()
        return data
    opt = torch.optim.AdamW(network.parameters(),lr=a.lr,weight_decay=.0001)
    criterion = nn.SmoothL1Loss(beta=a.beta/SCALE_MM)
    prng = np.random.default_rng(a.seed+1)
    pools = [np.flatnonzero(np.isin(t['phase'],k)) for k in (REMOVE,RETURN)]
    assert min(map(len,pools))>0
    assert a.batch%2==0
    indices = np.concatenate([prng.choice(p,(a.steps,a.batch//2),replace=True) for p in pools],1)
    batch = torch.from_numpy(indices).cuda()
    cfg = dict(cfg)
    info = dict(settings=vars(a),training=man,validation=test,order=sha(dst/'order.npz'),
        normalized=digest(cfg['mean'],cfg['sd'],cfg['floor'],cfg['gain']),indices=digest(indices),
        counts={'remove':len(pools[0]),'cover':len(pools[1])},
        n_parameters=sum(p.numel() for p in network.parameters()),hardware=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),numpy=np.__version__,python=sys.version,
        initial=digest(*(v.detach().cpu().numpy() for v in network.parameters())),
        code={n:sha(HERE/n) for n in ('features7.py','data7.py','train7.py')},checkpoints={})
    print('train',a.name,info['counts'],a.blind,info['n_parameters'],flush=True)
    curve,metrics = [],[]
    accum = torch.zeros((),device='cuda')
    start = time.perf_counter()
    for it in range(1,a.steps+1):
        lr = a.lr*(.002+.998*(1+np.cos(np.pi*(it-1)/a.steps))/2)
        for group in opt.param_groups:
            group['lr'] = float(lr)
        idx = batch[it-1]
        opt.zero_grad(set_to_none=True)
        output = network(x[idx])
        loss = criterion(output,target[idx])
        loss.backward()
        opt.step()
        accum.add_(loss.detach())
        if it%50==0 or it==a.steps:
            line = dict(step=it,lr=lr,loss=float(accum.item())/((it-1)%50+1))
            accum.zero_()
            data = pack()
            for tag,ds in sets.items():
                rows = report(ds,data,it,tag)
                line[tag+'_mm'] = rows[0]['mean_mm']
                if it in a.save or it==a.steps:
                    metrics.extend(rows)
            curve.append(line)
            if it in a.save or it==a.steps:
                path = dst/f'step{it}.npz'
                np.savez_compressed(path,**data)
                with torch.no_grad():
                    truth = network(x).cpu().numpy().astype(float)*(SCALE_MM*.001)
                prediction = forward(t['x'],data)
                error = np.abs(truth-prediction).max()
                assert error<1.e-6 and np.isfinite(error)
                print(it,line,'export error (m)',error,flush=True)
                info['checkpoints'][it] = dict(sha256=sha(path),export_max_m=error)
    info['seconds'] = time.perf_counter()-start
    table(dst/'curve.csv',curve)
    table(dst/'metrics.csv',metrics)
    dump(dst/'training.json',info)
    print('TRAIN_OK',info['seconds'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--steps',type=int,default=4000)
    p.add_argument('--save',nargs='*',type=int,default=[])
    p.add_argument('--seed',type=int,default=20261227)
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--lr',type=float,default=.0015)
    p.add_argument('--beta',type=float,default=.35,help='Smooth L1 threshold in mm')
    p.add_argument('--cloth',type=float,default=.080)
    p.add_argument('--dagger',nargs='*',default=[])
    p.add_argument('--blind',action='store_true')
    p.add_argument('--pilot',action='store_true')
    train(p.parse_args())

"""Write one prediction per original row. No state or action as model inputs."""
from study8 import *
from infer8 import Estimator
import torch,time,argparse

def forward_fixed(predictor,images,batch):
    # Keep the CUDA kernel shape invariant when the last batch is short.
    # Images do not share any attention, normalization, state or reduction.
    n=len(images)
    if n<batch:
        images=np.concatenate([images,np.repeat(images[-1:],batch-n,axis=0)])
    bed,_=predictor.batch392(images)
    return bed[:n].cpu().numpy()

def permuted_pass(dest,pixels,rr,predictor,batch,ordered):
    # The donor lookup happens before inference. The estimator sees RGB only.
    data=load(R/'dataset.npz')
    donor,kind=shuffle_index(rr,data)
    n=len(donor)
    ix=np.arange(n)+rr[0]['start']
    d=ix[donor]
    ei=data['ei'][ix]
    scene=np.array([r['scene'] for r in rr])[ei-rr[0]['idx']]
    start=time.perf_counter()
    part=dest/'shuffled_prediction.part.npy'
    target=np.lib.format.open_memmap(part,mode='w+',dtype='f4',shape=(n,1891,3))
    original=np.load(ordered,'r')
    differences=[]
    for i in range(0,n,batch):
        sl=slice(i,i+batch)
        images=pixels[d[sl]]
        target[sl]=forward_fixed(predictor,images,batch)
        differences.append(np.linalg.norm(original[donor[sl]]-target[sl],axis=2)*1000)
        if i%max(batch*200,1000)==0:print('shuffle',i,n,round(time.perf_counter()-start,1),flush=True)
    target.flush()
    del target
    delta=np.concatenate(differences)
    assert np.isfinite(delta).all()
    final=dest/'shuffled_prediction.npy'
    part.replace(final)
    np.savez_compressed(dest/'donors.npz',row=ix,donor=d,kind=kind)
    summary=dict(n=n,exact_phase=int((data['phase'][ix]==data['phase'][d]).sum()),
        same_period=int((data['period'][ix]==data['period'][d]).sum()),
        different_episode=int((ei!=ei[donor]).sum()),different_scene=int((scene!=scene[donor]).sum()),
        different_label=int((data['qhash'][ix]!=data['qhash'][d]).sum()),
        unique_donors=len(set(donor)),counts=dict(Counter(kind.tolist())),seed=SEED+839,
        input='second model pass on permuted RGB8 pixels',seconds=time.perf_counter()-start,
        ordered_sha256=sha(ordered),sha256=sha(final),donors_sha256=sha(dest/'donors.npz'),
        mean_difference_mm=float(delta.mean()),max_difference_mm=float(delta.max()))
    assert summary['different_episode']==n==summary['same_period']
    if batch==1:assert summary['max_difference_mm']==0,summary
    else:assert summary['max_difference_mm']<.01,summary
    dump(dest/'shuffle.json',summary)
    print('SHUFFLE_OK',summary['different_scene'],summary['exact_phase'],n,summary['max_difference_mm'],flush=True)

def run(pool,path=None,ckpt=None,batch=1):
    dest=folder(pool) if path is None else Path(path)
    dest.mkdir(exist_ok=True,parents=True)
    formal=pool=='comparison'
    ckpt=ckpt or R/'weights/visual.pt'
    if formal:
        lock=read(A/'freeze.json')
        assert dest.resolve()==folder(pool).resolve() and batch==lock['comparison']['batch']==1
        assert sha(ckpt)==lock['weights'] and sha(POLICY)==lock['policy']
        for k,v in lock['inputs'].items():assert sha(R/k)==v,k
        for k,v in lock['m7'].items():assert sha(M/k)==v,k
        for k,v in lock['code'].items():assert sha(E/k)==v,k
        assert sha(R/'calibration.json')==lock['calibration']
        if (dest/'inference.json').exists():raise FileExistsError('Comparison inference is already complete')
    if (A/'freeze.json').exists():
        assert batch==1 and sha(ckpt)==read(A/'freeze.json')['weights']
    pixels=cached('train' if pool=='demo' else pool)
    rr=episodes(pool)
    offset=rr[0]['start']
    n=sum(x['n'] for x in rr)
    assert pixels.dtype=='u1'
    start=time.perf_counter()
    torch.set_num_threads(1)
    predictor=Estimator(ckpt,DINO,R/'calibration.json','cuda')
    np.testing.assert_array_equal(load(A/'mesh.npz')['faces'],predictor.faces)
    target=dest/'prediction.part.npy'
    output=np.lib.format.open_memmap(target,mode='w+',dtype='f4',shape=(n,1891,3))
    for i in range(0,n,batch):
        images=pixels[offset+i:offset+min(i+batch,n)].copy()
        output[i:i+len(images)]=forward_fixed(predictor,images,batch)
        if i%max(batch*200,1000)==0:print('infer',pool,i,n,round(time.perf_counter()-start,1),flush=True)
    output.flush()
    seconds=time.perf_counter()-start
    assert np.isfinite(output).all()
    del output
    final=dest/'prediction.npy'
    target.replace(final)
    rec=dict(pool=pool,frames=n,start=offset,episodes=len(rr),sha256=sha(final),epoch=predictor.epoch,
        training_sha=sha(ckpt),dino_sha=sha(DINO),rig=sha(R/'calibration.json'),
        tail_padding=(-n)%batch,padding='none' if batch==1 else 'repeat last image, discard padded outputs',
        inputs='kinect_top_rgb, 392x392 centre crop',dtype='float32',units='m',frame='bed',batch=batch,seconds=seconds)
    if pool!='demo':permuted_pass(dest,pixels,rr,predictor,batch,final)
    dump(dest/'inference.json',rec)
    print('PREDICTION_OK',pool,n,predictor.epoch,rec['sha256'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('pool',choices=['demo','validation','train','comparison'])
    p.add_argument('--dir',type=Path)
    p.add_argument('--weights',type=Path)
    p.add_argument('--batch',type=int,choices=(1,32),default=1,help='32 is for development only')
    a=p.parse_args()
    run(a.pool,a.dir,a.weights,a.batch)

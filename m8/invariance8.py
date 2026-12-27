"""Reproduce end-batch numeric drift on validation, and verify the padding fix."""
from predict8 import *

def check(weights,out):
    torch.set_num_threads(1)
    model=Estimator(weights,DINO,R/'calibration.json','cuda')
    pixels=cached('validation')
    rr=episodes('validation')
    off=rr[0]['start']
    d,_=shuffle_index(rr,load(R/'dataset.npz'))
    n=len(d)
    assert n%32==2 and len(np.unique(d))==n
    # A short validation batch can move to the middle after shuffling.
    # Recreate both possible CUDA shapes for the actual affected inputs.
    last=np.arange(n-n%32,n)
    j=np.unique(np.r_[last,np.flatnonzero(d>=last.min())])
    def gather(ix,order):
        pre=ix//32*32
        batch=pixels[off+order[pre:pre+32]]
        padded=forward_fixed(model,batch,32)
        native=model.batch392(batch)[0].cpu().numpy() if len(batch)<32 else padded
        return native[ix%32],padded[ix%32]
    items=[]
    for i in j:
        x,xx=gather(d[i],np.arange(n))
        y,yy=gather(i,d)
        delta=np.linalg.norm(x-y,axis=1)*1000
        fix=np.linalg.norm(xx-yy,axis=1)*1000
        assert fix.max()<.01
        items.append(dict(local_row=int(i),donor=int(d[i]),native_max_mm=float(delta.max()),
                     native_mean_mm=float(delta.mean()),padded_max_mm=float(fix.max()),padded_mean_mm=float(fix.mean())))
    rgb=pixels[544:576].copy()
    one=forward_fixed(model,rgb[3:4],1)[0]
    batched=forward_fixed(model,rgb,32)[3]
    offset_mm=np.linalg.norm(one-batched,axis=1)*1000
    single=dict(episode='teacher/tr00',tick=4175,b1_vs_b32_mm=float(offset_mm.mean()),
                b1_vs_b32_max_mm=float(offset_mm.max()),evaluation_batch=1)
    proof=dict(pool='validation',epoch=model.epoch,sha256=sha(weights),frames=n,batch=32,tail=n%32,
        single=single,
        changed_slots=items,native_max_mm=max(x['native_max_mm'] for x in items),
        padded_max_mm=max(x['padded_max_mm'] for x in items))
    dump(out,proof)
    print('TAIL_NUMERIC_OK',len(j),proof['native_max_mm'],proof['padded_max_mm'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,default=R/'weights/visual.pt')
    p.add_argument('--out',type=Path,default=A/'invariance.json')
    a=p.parse_args()
    check(a.weights,a.out)

"""Convert an M7 camera specification, then audit a same-tick alternate render.

Only a training episode can be used by this sensitivity exercise. The alternate
render is deliberately separate from all fitting, selection and comparison.
"""
import argparse
from common8 import *
from geometry7 import pose, intrinsics
from input8 import calibration, project

def convert(config,roi=None):
    cfg=read(config)
    d=cfg['devices']['kinect_top']
    assert d['enabled'] and d['mount']['parent']=='bed'
    op=d['rgb']
    w,h=op['width'],op['height']
    size=min(w,h)
    if roi is None:roi=[(w-size)//2,(h-size)//2,size]
    x,y,side=roi
    assert side>0 and -side<x<w and -side<y<h
    assert op['fx']>0 and op['fy']>0
    T=pose(d['mount']['T_parent_rgb'])
    K=intrinsics(op)
    out=calibration(K,T,w,h,roi,cfg['version'])
    model=op['distortion']['model']
    weights=op['distortion']['coefficients']
    assert len(weights)=={'none':0,'brown_conrady':5,'rational':8}[model]
    if any(weights):
        out['distortion']={'brown_conrady':'brown5','rational':'brown8'}[model]
        out['coefficients']=weights
    out['source_sha256']=sha(config)
    out['status']={k:d[k]['status'] for k in ['mount','rgb']}
    return out

def rerender(args):
    from sample7 import Sample
    from infer8 import Estimator,wire,rectified
    import torch,cv2
    torch.set_num_threads(1)
    path=args.capture
    dest=args.out
    ep=read(path/'capture_complete.json')['episode']
    rr={k['episode']:k for k in captures() if k['pool']=='train'}
    if ep not in rr:raise ValueError('Select a training source for this diagnostic.')
    r=rr[ep]
    new=Sample(path)
    old=Sample(camdir(ep))
    assert new.info['mode']==old.info['mode']=='control'
    assert new.info['original']==old.info['original'] and new.info['version']!=old.info['version']
    converted=convert(path/'calibration/cameras.json',args.roi)
    dump(dest/'calibration.json',converted)
    T=np.asarray(converted['T_bed_optical'])
    K=np.asarray(converted['K'])
    np.testing.assert_array_equal(new.pose[TOP+'_K'],K)
    np.testing.assert_allclose(new.pose[TOP+'_T_bed_optical'],np.broadcast_to(T,(len(new.pose['tick']),4,4)),atol=1.e-9)
    np.testing.assert_array_equal(new.index[TOP+'_tick'],new.state['tick'])
    i=np.searchsorted(old.state['tick'],new.state['tick'])
    np.testing.assert_array_equal(old.index[TOP+'_tick'][i],new.index[TOP+'_tick'])
    for f in ['tick','cloth_sha256','j','gap','tip','phase']:
        np.testing.assert_array_equal(new.state[f],old.state[f][i])
    ref=np.load(R/'truth.npy','r')[indices(r)]
    base=Estimator(args.weights,DINO,R/'calibration.json',args.device)
    changed=Estimator(args.weights,DINO,dest/'calibration.json',args.device)
    each=[]
    def save(name,img):
        (dest/name).write_bytes(cv2.imencode('.png',img[:,:,::-1])[1].tobytes())
    for k,j in enumerate(i):
        tick=int(new.state['tick'][k])
        raw=old.picture(TOP,int(j))
        alt=new.picture(TOP,k)
        a,_=base.predict(raw)
        b,_=changed.predict(alt)
        q=ref[j]
        pix,z=project(q,K,np.linalg.inv(T))
        uv,z=project(q,converted['K392'],np.linalg.inv(T))
        inside=((z>0)&(uv.min(1)>=-.5)&(uv.max(1)<391.5))
        ea,eb,move=[np.linalg.norm(m,axis=1)*1000 for m in (a-q,b-q,b-a)]
        row=dict(tick=tick,source=ep,state=str(new.state['cloth_sha256'][k]),
             original_rgb=digest(raw),replacement_rgb=digest(alt),in_roi=int(inside.sum()),
             original_mm=float(ea.mean()),replacement_mm=float(eb.mean()),change_mm=float(move.mean()))
        each.append(row)
        if tick==args.example or (args.example is None and k==len(i)//2):
            save('original.png',raw)
            save('replacement.png',alt)
            save('replacement_overlay.png',wire(rectified(alt,converted),b,converted))
            np.savez_compressed(dest/'example.npz',tick=tick,actual=q,base=a,changed=b,uv=pix,uv392=uv)
    table(dest/'frames.csv',each)
    proof=dict(source=ep,from_version=old.info['version'],to_version=new.info['version'],weights=sha(args.weights),
       from_f=old.pose[TOP+'_K'][0,0],to_f=K[0,0],capture=sha(path/'capture_complete.json'),
       calibration=sha(dest/'calibration.json'),matched=len(each),different=sum(x['original_rgb']!=x['replacement_rgb'] for x in each),
       first=each[0]['tick'],last=each[-1]['tick'],example=args.example,selection=False,aggregate=False,
       **{k:float(np.mean([x[k] for x in each])) for k in ('original_mm','replacement_mm','change_mm')})
    dump(dest/'sensitivity.json',proof)
    print('RENDER_CHECKED',proof['matched'],proof['different'],proof['original_mm'],proof['replacement_mm'],flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    src=a.add_mutually_exclusive_group(required=True)
    src.add_argument('--config',type=Path,help='complete M7 cameras.json, including the static mount')
    src.add_argument('--capture',type=Path,help='control subset with the new calibration')
    a.add_argument('--roi',type=int,nargs=3,metavar=('X','Y','SIZE'))
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    a.add_argument('--example',type=int)
    a.add_argument('--weights',type=Path,default=R/'weights/visual.pt')
    args=a.parse_args()
    if args.config:
        dump(args.out,convert(args.config,args.roi))
        print('CALIBRATION',args.out,sha(args.out))
    else:
        args.out.mkdir(exist_ok=False,parents=True)
        rerender(args)

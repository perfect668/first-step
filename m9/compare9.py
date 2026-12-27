"""Development only. Compare same-tick live sensor, full rig and archived RGB."""
from types import SimpleNamespace as NS
from pathlib import Path
import numpy as np
from PIL import Image
from common9 import *
from features7 import Policy,observe,IDS
from motion import Kinematics
from screen import Entry
from policy import first_pick
from regrasp import cover
from cloth import Grip
from streams7 import read_rgb
from optics7 import Render,settings
from camera9 import Live
from eye9 import predict
from condition9 import condition

class Scanned(Exception):pass

def select(q,m,cfg,k,guard,j,gap,first):
    k.at=k.fk(j.copy(),gap)
    def note(e,**d):
        assert e in ('scan','rescan')
        raise Scanned(d['selected'])
    s=NS(kin=k,cfg=cfg,guard=guard,q=q,env=NS(mesh=m),note=note)
    try:
        (first_pick if first else cover)(s)
    except Scanned as stop:
        val=stop.args[0]
        return (val['i'] if isinstance(val,dict) else val) if val is not None else -1
    except ValueError as err:
        if first and str(err)=='no feasible near edge':return -1
        raise
    raise AssertionError('expected scan event')

def run():
    out=Z/'dev/old'
    out.mkdir(parents=True,exist_ok=True)
    c,mesh=nominal()
    k=Kinematics(c)
    guard=Entry(c,k)
    policy=Policy(POLICY)
    rows=[]
    for ep in ['teacher/tr00','formal/ab01/B','formal/ab02/B','formal/ab05/A']:
        src=O/ep
        cam=RGBD/'rig-v2/control'/ep
        cfg=settings()
        assert cfg==read(cam/'calibration/cameras.json')
        view=load(src/'frames.npz')
        ind=load(cam/'index.npz')
        poses=load(cam/'calibration/poses.npz')
        ticks=view['tick']
        assert np.array_equal(ticks,ind[TOP+'_tick'])
        s1=read(src/'states.json')['S1']['tick']
        shots=[1440,1815,2130,2135,s1]
        if ep.endswith('/B'):shots+=[read(src/'events.json')[i]['tick'] for i,r in
                            enumerate(read(src/'events.json')) if r['event']=='release'][-1:]
        live=Live(src,view['j'][0],view['gap'][0])
        full=Render(src,cfg,view)
        network=load(src/'network.npz') if (src/'network.npz').exists() else {}
        for tick in sorted(set(shots)):
            i=(tick-1440)//5
            j,gap,tip,q=[view[a][i] for a in ('j','gap','tip','q')]
            assert ticks[i]==tick==ind[TOP+'_tick'][i]
            np.testing.assert_allclose(poses[TOP+'_T_bed_optical'][i],read(FILES['calibration'])['T_bed_optical'])
            now=live.expose(tick,q,j,gap)
            ref=full.frame(i,tick,q)
            assert len(ref)==4 and np.array_equal(now,ref[TOP][0])
            old=read_rgb(cam/'observations/kinect_top_rgb.mp4',24,i,(1080,1920))
            delta=lambda a:float(abs(a.astype('f')-now).mean())
            err=[delta(a) for a in [old,old[:,:,::-1],old[::-1],old[:,::-1]]]
            assert min(err[1:])>err[0]
            qa,_,ha=predict(now)
            qb,_,hb=predict(old)
            qc,rep=condition(qa,Grip.empty(tip,gap),mesh)
            delta_mm=np.linalg.norm(qa-qb,axis=1)*1.e3
            r=dict(episode=ep,**live.samples[-1],frame=i,full_rgb=array_sha(ref[TOP][0]),
                   jpg_mp4=array_sha(old),roi_live=ha,roi_archive=hb,mae=err[0],bgr_mae=err[1],
                   flip_vertical_mae=err[2],flip_horizontal_mae=err[3],mean_mm=delta_mm.mean(),
                   p95_mm=np.quantile(delta_mm,.95),ids64_mm=delta_mm[IDS].mean(),
                   conditioning_mm=rep['mean_mm'])
            if tick in (1440,s1):
                for m,v in [('live',qa),('archive',qb),('processed',qc),('true',q)]:
                    r['edge_'+m]=select(v,mesh,c,k,guard,j,gap,tick==1440)
            if network and tick in network['tick']:
                pos,=np.flatnonzero(network['tick']==tick)
                def action(v):
                    x=observe(v,tip,gap,*[network[z][pos] for z in ('phase','cursor','anchor')])
                    return policy(x)
                np.testing.assert_allclose(action(q),network['action'][pos],atol=1.e-8)
                r['action_mm']=np.linalg.norm(action(qa)-action(qb))*1000
                r['true_live_action_mm']=np.linalg.norm(action(qa)-action(q))*1000
                r['phase']=network['phase'][pos]
            if ep=='formal/ab02/B' and tick in (1440,1815,2130,2135):
                for tag,img in [('live',now),('archive',old)]:
                    Image.fromarray(img).save(out/f'ab02_{tick}_{tag}.png',compress_level=3)
            print(ep,tick,err[0],delta_mm.mean(),r.get('edge_live'),r.get('action_mm'),flush=True)
            rows.append(r)
    guard.close()
    assert len(rows)>=20
    table(out/'same_tick.csv',rows)

if __name__=='__main__':run()

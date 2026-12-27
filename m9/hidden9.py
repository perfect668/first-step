"""Counterfactual test. Change an unobserved backing store behind the same RGB.
Rebuild public M5 schedule from earlier robot poses only, never action labels.
No simulation resets on the production path. All samples in this test are old.
"""
from types import SimpleNamespace as NS
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from common9 import *
from common7 import spec
from camera9 import Live
from eye9 import predict
from condition9 import condition
from control9 import Control
from accelerator9 import PlanningService
from diagnostic9 import start_visible,advance
from kin7 import Schedule
from motion import Command
from regrasp import cover
import policy

def schedule(close,current):
    class End(Exception):pass
    def keep(knots):raise End(knots)
    obj=NS(kin=NS(at=close,curve=keep),grip=NS(ids=[0]))
    with patch.object(policy,'first_pick',lambda s:None):
        try:policy.full(obj)
        except End as r:
            rotations=[(key,T[:3,:3].copy(),s,dt) for key,T,s,dt,_ in r.args[0]]
    return Schedule.removal(close,current.tip[:3,3],rotations)

class Fixed:
    """An explicit in-memory double of the wire protocol, holding decoy data."""
    def __init__(self,images,q,ids,local):
        self.images=images
        self.private=NS(q=q,ids=ids,local=local)
        self.private_hash=digest(q,ids,local)
        self.commands=[]
        self.planning=PlanningService()
        self.inputs=[]
        self.requests=[]
    def request(self,kind,tick,*args):
        self.requests.append((kind,tick))
        if kind=='observe':return self.images[tick].copy()
        if kind=='do':
            phase,cmd,close,release=args
            self.commands.append(digest(tick,phase,cmd.tip,cmd.gap,cmd.j,close,release))
            return cmd.j.copy(),cmd.gap
        if kind=='setup':
            self.inputs.append(digest(args[0],args[1].sha,args[2],args[3]))
        if kind=='plan':
            from planner9 import fingerprint
            obs,sch,index,x,u=args
            self.inputs.append(digest(fingerprint(obs),sch.anchor,index,x,u,
                np.stack([f.rotation for f in sch.frames]),np.stack([f.support for f in sch.frames])))
        return self.planning.request(kind,tick,*args)

def public_pose(v,i):
    return Command(v['j'][i].copy(),float(v['gap'][i]),v['tip'][i].copy(),v['tip'][i].copy())

class Seen(Exception):pass

def run(label):
    out=Z/'dev'/label
    a=out/'C'
    dst=out/'hidden_test'
    dst.mkdir(parents=True,exist_ok=True)
    record=spec('ab02')
    h=load(a/'raw.npz')
    j=2130-1440
    clk=public_pose(h,1815-1440)
    curr=public_pose(h,j)
    images={t:np.array(Image.open(a/f'live_{t}.png')) for t in [1440,1815,2130,2135,2140,2145]}
    history=curr,schedule(clk,curr),images[1440],images[1815],clk.tip
    tr=Z/'dev/first/normal/tr00/C'
    vf=load(tr/'frames.npz')
    cam=Live(tr,vf['j'][0],vf['gap'][0])
    shots={}
    for m in read(tr/'acquire.json')['render']:
        t=m['tick']
        i=(t-1440)//5
        rgb=cam.expose(t,vf['q'][i],vf['j'][i],vf['gap'][i]).copy()
        assert array_sha(rgb)==m['rgb']
        shots[t]=rgb
    scene=O/'formal/ab02/B'
    frame=load(scene/'frames.npz')
    s1=read(scene/'states.json')['S1']['tick']
    k=(s1-1440)//5
    spare={s1:cam.expose(s1,frame['q'][k],frame['j'][k],frame['gap'][k]).copy()}
    for r in read(scene/'events.json'):
        if r['event']=='spread_check':
            t=r['tick']
            if t in spare:continue
            i=(t-1440)//5
            if frame['tip'][i,0,3]>.690:
                spare[t]=cam.expose(t,frame['q'][i],frame['j'][i],frame['gap'][i]).copy()
                break
    cases=[(h['q'][j],h['ids'][j],h['held_xyz'][j]),
           (np.roll(h['q'][j],100,axis=0)+[.23,-.16,.11],np.array([90,91]),np.ones((2,3))*.025)]
    results=[]
    for group in 'CD':
        trials=[]
        for n,case in enumerate(cases):
            seed=record['seed']
            fill=Fixed(shots,*case)
            s=Control(fill,True,group=='D',seed)
            try:policy.first_pick(s)
            except ValueError:raise AssertionError('tr00 must complete approach')
            id1=next(e['selected'] for e in s.events if e['event']=='scan')
            assert len(fill.commands)==75
            s.guard.close()
            fold=Fixed(spare,*case)
            s=Control(fold,True,group=='D',seed)
            s.initial=condition(predict(images[1440])[0],s.grip,s.env.mesh)[0]
            s.env.tick=s1
            s.kin.at=s.last=public_pose(frame,k)
            def log(name,**kw):
                if name=='rescan':raise Seen(kw['selected'])
            s.note=log
            try:cover(s)
            except Seen as e:id2=e.args[0]['i'] if e.args[0] else None
            s.env.tick=t
            s.last=public_pose(frame,i)
            fraction=s.fraction()
            s.guard.close()
            back=Fixed(images,*case)
            s=start_visible(back,group=='D',seed,history,False)
            advance(s,2)
            r=back.planning.receding
            dest=dst/f'{group}{n}'
            dest.mkdir(exist_ok=True)
            s.save(dest)
            back.planning.save(dest)
            proof=dict(backend=back.private_hash,fixed_rgb=digest(*(array_sha(x) for y in
                       (shots,spare,images) for x in y.values())),first=id1,second=id2,tip_x=frame['tip'][i,0,3],
                       fraction=fraction,trigger=bool(fraction>=.987 and frame['tip'][i,0,3]>.690),
                       approach=digest(*fill.commands),control=back.commands,phases=[str(r['phase']) for r in s.actions],
                       issued=[r['issued'].tolist() for r in s.actions],inputs=back.inputs,
                       rng=[digest(w['noise']) for w in r.log] if r else [],
                       phases_ticks=digest(str(fill.requests+fold.requests+back.requests)))
            trials.append(proof)
        assert trials[0]['backend']!=trials[1]['backend']
        for key in trials[0]:
            if key!='backend':assert trials[0][key]==trials[1][key],key
        assert len(trials[0]['inputs'])==(3 if group=='D' else 0)
        live=load(out/group/'network.npz')
        np.testing.assert_allclose(trials[0]['issued'][0],live['issued'][0],atol=1e-12)
        results.append(dict(group=group,passed=True,runs=trials))
        print('INVARIANT',group,proof['first'],proof['second'],proof['inputs'],flush=True)
    dump(out/'hidden.json',results)

if __name__=='__main__':
    import sys
    run(sys.argv[1])

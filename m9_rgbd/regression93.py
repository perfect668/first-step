"""Verify stock replay against M9, and negative controls for observation isolation."""
from pathlib import Path
from types import SimpleNamespace
import sys,os
import numpy as np
from common9 import Z,read,load,dump,sha,digest,array_sha
from clock7 import unpack
from clips93 import read_images
from rig93 import CHANNELS,TR,packet,validate
from fuse93 import SETTINGS
from controller93 import Control,play

def eq_arrays(a,b):
    for k,x in a.items():
        if k.endswith('_ms'):continue
        np.testing.assert_array_equal(x,b[k],err_msg=k)

def stock(out):
    old=Path(os.environ['H9'])/'dev/first/normal/tr00/C'
    assert out.name=='G0' and out.parent.name=='tr00'
    ev=lambda p,k:[e for e in read(p/'observer.json') if e['event']==k]
    n={}
    for f in ('estimate','frames','commands','motion','intersections'):
        a=load(old/(f+'.npz'))
        b=load(out/(f+'.npz'))
        eq_arrays(a,b)
        n[f]=len(a['tick'])
    for name in ('scan','aim','estimated_close','stopped'):
        assert ev(old,name)==ev(out,name),name
    r1,r2=(read(p/'acquire.json')['render'] for p in (old,out))
    assert [(r['tick'],r['rgb']) for r in r1]==[(r['tick'],r['images'][TR]) for r in r2]
    q1,q2=[unpack(p/'q120.zst') for p in (old,out)]
    np.testing.assert_array_equal(q1,q2)
    for f in ('events','audit','scores','states','support'):
        assert read(old/(f+'.json'))==read(out/(f+'.json')),f
    a,b=[read(p/'complete.json')['result'] for p in (old,out)]
    assert dict(a,name=b['name'])==b
    rec=dict(reference=str(old),path=str(out),counts=n,q120=digest(q1),rgb=r1[0]['rgb'],matched_images=len(r1),
             selected=ev(out,'scan')[0]['selected'],estimate=ev(out,'estimated_close')[0],
             close=next(e for e in read(out/'events.json') if e['event']=='close'),
             result=b,old=sha(old/'complete.json'),new=sha(out/'complete.json'))
    dump(out.parents[1]/'stock.json',rec)
    print('Stock reproduced',n,b['closed'],b['reasons'][0])

class Replacement:
    """Re-serve physical-side packets with real or replaced hidden sidecars.
    Saved original bytes are checked before filtering by camera channel.
    The test checks every command before it advances the replay frame.
    """
    def __init__(self,p,replace):
        self.p=p
        assert read(p/'condition.json')['full_images']
        self.mode=SETTINGS['group'][p.name][0]
        self.frames={r['tick']:r for r in read(p/'acquire.json')['render']}
        self.K=read(p/'camera.json')['native']
        self.hidden=load(p/'frames.npz')
        self.common=[]
        self.private=[]
        self.replace=replace
        self.commands=load(p/'commands.npz') if (p/'commands.npz').exists() else dict(tick=[])
        self.step=0
        self.states=read(p/'states.json')
        self.tick=1440
    def request(self,kind,tick,*args):
        assert tick==self.tick
        if kind=='observe':
            item=self.frames[tick]
            f=self.p/'images'/(str(tick)+'.zst')
            assert item['archive']==sha(f)
            images=read_images(f)
            assert item['images']=={k:array_sha(x) for k,x in images.items()}
            i=(tick-1440)//5
            assert int(self.hidden['tick'][i])==tick
            hidden={k:self.hidden[k][i] for k in ('q','v','ids','count')}
            hidden.update(seed=read(self.p/'condition.json')['scene']['seed'],face=np.arange(10),flag=False,
                          score=read(self.p/'scores.json')['S0']['right_calf']['fraction'],visibility=np.ones(1891))
            if self.replace:
                hidden={k:np.full_like(v,-7,dtype='i8') for k,v in hidden.items()}
            self.private.append(digest(*hidden.values()))
            cal={k+'_K':np.asarray(self.K[k]) for k in CHANNELS}
            cal.update({k+'_T_bed_optical':np.asarray(item['T'][k])[None] for k in CHANNELS})
            # Inject sidecars into the acquisition container; only named
            # image channels, K, T and clock may reach the sealed controller.
            p=packet(tick,dict(images,**hidden),dict(cal,**hidden),0,self.mode)
            validate(p,self.mode,tick)
            self.common.append(digest(tick,*[v[k] for v in p['views'].values() for k in ('K','T','raw')]))
            return p
        if kind=='wait':
            name,n=args
            self.tick+=n
            assert self.tick==self.states[name]['tick']
            return None
        assert kind=='do'
        phase,cmd,close,release=args
        i=self.step
        for key,val in dict(tick=tick,phase=phase,j=cmd.j,tip=cmd.tip,gap=cmd.gap,close=close,release=release).items():
            np.testing.assert_array_equal(val,self.commands[key][i],err_msg=f'{tick} {key}')
        self.tick+=5
        self.step+=1
        return self.commands['j'][i],self.commands['gap'][i]

def replay(p):
    port=Replacement(p,True)
    s=Control(port,p.name)
    stop=play(s)
    s.guard.close()
    assert port.step==len(port.commands['tick']) and len(port.common)==len(port.frames)
    rec={k:np.stack([e[k] for e in s.measurements]) for k in s.measurements[0]}
    eq_arrays(load(p/'estimate.npz'),rec)
    old=read(p/'observer.json')
    drop_clock=lambda x:{k:v for k,v in x.items() if not k.endswith('_ms')}
    import json
    new=json.loads(json.dumps(s.events,default=lambda x:x.tolist()))
    assert list(map(drop_clock,old))==list(map(drop_clock,new))
    if s.actions:
        a={k:np.stack([x[k] for x in s.actions]) for k in s.actions[0]}
        eq_arrays(load(p/'network.npz'),a)
    # Verify input identity under replacement independently of policy code.
    unmodified=Replacement(p,False)
    for t in unmodified.frames:
        unmodified.tick=t
        unmodified.request('observe',t)
    assert unmodified.common==port.common
    assert all(a!=b for a,b in zip(unmodified.private,port.private))
    data=dict(path=str(p),group=p.name,n=len(port.frames),n_commands=port.step,n_actions=len(s.actions),
        sha=sha(p/'complete.json'),inputs=digest(port.common),actual_sidecars=digest(unmodified.private),
        replaced_sidecars=digest(port.private),decisions_match=True,estimates_equal=True,
        n_verified=sum(e['event']=='verified_close' for e in new),stopped=stop)
    dump(p.parents[1]/f'{p.parent.name}_{p.name}_swap.json',data)
    print('All decision records identical',data['n'],data['n_commands'],data['n_actions'])
if __name__=='__main__':
    task,tag,key,group=sys.argv[1:]
    {'stock':stock,'swap':replay}[task](Z/'dev'/tag/key/group)

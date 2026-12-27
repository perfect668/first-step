"""Labelled development fixtures. Never reachable from the formal entry point."""
from pathlib import Path
import multiprocessing as mp
from itertools import islice
import numpy as np
from PIL import Image
from common9 import *
from common7 import spec
from control9 import Control,Channel
from kin7 import StudentArm
from motion import CLOSED
from eye9 import predict
from pinch import capture
from cloth import Grip
from condition9 import condition
from body9 import Body
from episode import Episode
from queue9 import DRAIN
import policy,time

class Handoff(Exception):pass

class Primer(Body):
    """Use an actual old M7 truth-guided scripted grasp up to clear_rim only."""
    def __init__(self,out,record):
        super().__init__(out,record,True,False)
        self.kin=StudentArm(self.cfg)
        self.last=self.kin.at
        self.images={1440:self.observe().copy()}

    def close(self):
        super().close()
        self.images[self.env.tick]=self.observe().copy()

    def play(self,phase,commands,**options):
        if phase=='to_knee':raise Handoff()
        Episode.play(self,phase,commands,**options)

    def observe(self):
        rgb=super().observe()
        Image.fromarray(rgb).save(self.out/f'live_{self.env.tick}.png',compress_level=1)
        return rgb

def start_visible(port,refine,seed,history,audit):
    # Public inputs at handoff: robot command / schedule, S0 & closure images
    # for earlier controller events. No cloth, true material label or grip.
    last,plan,home,closed,close_pose=history
    s=Control(port,True,refine,seed,audit)
    s.initial=condition(predict(home)[0],s.grip,s.env.mesh)[0]
    g=Grip.empty(close_pose,CLOSED)
    q=condition(predict(closed)[0],g,s.env.mesh)[0]
    estimate=capture(g,q,s.env.mesh)
    s.note('diagnostic_closure',**g.state(),**estimate,measured_at=1815)
    # Positive-binding stress test only. If the controller would have stopped
    # we explicitly assume a centred grasp on the nearest *predicted* edge.
    if not len(g.ids):
        near=s.env.mesh['near']
        mids=(q[near[:-1]]+q[near[1:]])*.5
        j=int(np.argmin(np.linalg.norm(mids-g.T[:3,3],axis=1)))
        g.ids=near[j:j+2].astype('i4')
        g.local=np.array([[.015,0.,-.00023],[-.015,0.,-.00023]])
        s.note('diagnostic_assumption',**g.state())
    g.T=last.tip.copy()
    s.grip=g
    s.kin.at=s.last=last
    s.kin.mount(last.j[:4])
    s.kin.schedule=plan
    s.env.tick=2130
    return s

def advance(s,n):
    for cmd in islice(s.held('to_knee'),n):
        s.send('to_knee',cmd,False,False)
        s.controls[-1]['generate_ms']=0.
    s.context='next'
    s.sense()

def worker(pipe,group,seed,history,out):
    s=start_visible(Channel(pipe),group=='D',seed,history,True)
    try:
        advance(s,3)
        stop=None
    except ValueError as err:
        stop=str(err)
        s.note('stopped',reason=stop)
    s.save(out)
    pipe.send(('end',s.env.tick,stop))
    pipe.close()

def replay(key,group,dst):
    record=spec(key)
    np.random.seed(record['seed'])
    out=dst/group
    b=Primer(out,record)
    try:policy.full(b)
    except Handoff:pass
    assert b.env.tick==2130 and len(b.grip.ids)>0 and b.last.gap==CLOSED
    k=1815-1440
    assert b.rows[k][0]==1815 and b.rows[k][1]=='close'
    history=(b.last,b.kin.schedule,b.images[1440],b.images[1815],b.rows[k][4])
    ctx=mp.get_context('spawn')
    parent,child=ctx.Pipe()
    p=ctx.Process(target=worker,args=(child,group,record['seed'],history,out))
    p.start()
    child.close()
    try:b.serve(parent)
    finally:
        parent.close()
        p.join(30)
        if p.is_alive():p.terminate();p.join()
    if p.exitcode:raise RuntimeError(('fixture error',p.exitcode))
    b.save()
    d=load(out/'raw.npz')
    first=np.flatnonzero(d['tick']==2130)[0]
    net=load(out/'network.npz')
    obs=load(out/'estimate.npz')
    assert len(net['tick'])==3 and len(obs['tick'])==4
    np.testing.assert_array_equal(obs['tick'],[2130,2135,2140,2145])
    np.testing.assert_array_equal(net['tick'],obs['tick'][:-1])
    np.testing.assert_array_equal([a['rgb'] for a in b.cam.samples[2:]],obs['rgb'])
    seal=digest(*(d[k][:first+1] for k in ('tick','j','gap','tip','count','ids','q','v')))
    truth=d['q'][first::5]
    receipt=dict(fixture='true first pick, then positive RGB-held diagnostic, excluded',
           key=key,group=group,through_2130=seal,actual_at_handoff=d['ids'][first],observed=obs['rgb'],
           sensor_ticks=obs['tick'],actions=net['issued'],network=net['action'],trust='diagnostic only')
    np.savez_compressed(out/'adjacent.npz',**obs,truth=truth,action=net['action'],issued=net['issued'],x=net['obs'])
    if group=='D':
        a=load(out/'decisions.npz')
        assert a['swap'][0] and not a['fatal'].any()
        receipt.update(input=a['input_hash'],swap=a['swap'][0],
                  prediction_mm=np.linalg.norm(a['q_first']-truth[1:],axis=2).mean(1)*1000)
    dump(out/'receipt.json',receipt)
    return history,receipt

def run(tag):
    assert time.time()<DRAIN
    out=Z/'dev'/tag
    histories=[]
    for g in 'CD':
        assert time.time()<DRAIN
        h,r=replay('ab02',g,out)
        histories.append(r)
    a,b=histories
    assert a['through_2130']==b['through_2130'] and a['observed'][0]==b['observed'][0]
    np.testing.assert_array_equal(a['network'][0],b['network'][0])
    dump(out/'paired.json',histories)
    print('ADJACENT',histories,flush=True)

if __name__=='__main__':
    import sys
    run(sys.argv[1])

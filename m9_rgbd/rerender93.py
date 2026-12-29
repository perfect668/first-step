"""Replay the closed-loop decisions, without re-simulating an episode.

An isolated execution-side adapter renders M7 from the complete stored sequence
and checks every uncompressed picture, including those saved only by digest.
The controller receives the calibrated subset only. Each replay command must
equal the recorded command before the adapter can advance its cursor.
"""
import argparse,sys,json,os,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from unittest.mock import patch
import numpy as np
from common9 import Z,load,read,digest,sha,array_sha,table,SENSOR
from queue9 import atomic,lock
from optics7 import Render,settings
from rig93 import TR,CHANNELS,packet,validate
from clips93 import read_images
from evaluate93 import GROUPS
from fuse93 import SETTINGS
from controller93 import Control,play
from regression93 import Replacement,eq_arrays
from eye9 import predict
import controller93

class Timeline(Replacement):
    def __init__(self,p,network):
        self.p=p
        self.mode=SETTINGS['group'][p.name][0]
        self.frames={r['tick']:r for r in read(p/'acquire.json')['render']}
        self.K=read(p/'camera.json')['native']
        self.hidden=load(p/'frames.npz')
        self.r=Render(p,settings(),self.hidden)
        self.commands=load(p/'commands.npz') if (p/'commands.npz').exists() else dict(tick=[])
        self.step=0
        self.tick=1440
        self.states=read(p/'states.json')
        self.images=[]
        self.archived=0
        self.renders=0
        self.net=network
        self.ref=load(p/'estimate.npz')
        self.order=list(self.frames)
        self.max_pose=0.
        self.predictions=0
    def request(self,kind,tick,*args):
        if kind!='observe':return super().request(kind,tick,*args)
        assert tick==self.tick==self.order[self.renders]
        item=self.frames[tick]
        i=(tick-1440)//5
        assert int(self.hidden['tick'][i])==tick
        images={k:v[0] for k,v in self.r.frame(i,tick,self.hidden['q'][i]).items()}
        hashes={k:array_sha(img) for k,img in images.items()}
        assert hashes==item['images'],(self.p,tick,[k for k in hashes if hashes[k]!=item['images'][k]])
        if item.get('archive'):
            f=self.p/'images'/(str(tick)+'.zst')
            assert item['archive']==sha(f)
            original=read_images(f)
            for k,v in original.items():np.testing.assert_array_equal(images[k],v)
            self.archived+=1
        self.images.extend(hashes[k] for k in CHANNELS)
        # Check independently propagated poses. Reuse the exact logged doubles
        # when presenting the verified uncompressed pixels to the controller.
        cal={}
        for k in CHANNELS:
            mat=np.array(item['T'][k])
            error=float(np.max(np.abs(self.r.cal[k+'_T_bed_optical'][i]-mat)))
            assert error<2e-12
            self.max_pose=max(self.max_pose,error)
            np.testing.assert_array_equal(self.r.cal[k+'_K'],self.K[k])
            cal[k+'_K']=np.array(self.K[k])
            cal[k+'_T_bed_optical']=mat[None]
        raw=packet(tick,images,cal,0,self.mode)
        validate(raw,self.mode,tick)
        self.renders+=1
        return raw
    def prediction(self,rgb):
        i=self.predictions
        assert i==self.renders-1 and self.ref['tick'][i]==self.tick
        assert self.ref['rgb'][i]==array_sha(rgb)
        q0,code=self.ref['raw'][i],self.ref['crop'][i]
        self.predictions+=1
        if not self.net:return q0.copy(),0.,str(code)
        q,elapsed,crop=predict(rgb)
        assert crop==code
        np.testing.assert_array_equal(q,q0)
        return q,elapsed,crop

class TerminalIK:
    """Listen to the stock solver on replay, recording only its argument on failure.
    Never substitute a goal, a joint solution or a different limit. A second
    calculation is made after the controller has already terminated.
    """
    def __init__(self,ctrl):
        self.ctrl=ctrl
        self.r=ctrl.kin.r
        self.original=self.r.solve
        self.failed=None
    def solve(self,target,seed):
        try:return self.original(target,seed)
        except ValueError as error:
            self.failed=(self.ctrl.env.tick,str(error),self.r.base.copy(),target.copy(),seed.copy())
            raise
    def describe(self,stopped):
        from scipy.spatial.transform import Rotation
        row=dict(ik_terminal=0,ik_iterations=None,ik_joint=None,ik_side=None,ik_nearest_rad=None,
                 ik_at_guard=None,ik_clipped_joints=None,ik_xyz_error_mm=None,ik_rot_error_deg=None,
                 ik_goal_x=None,ik_goal_y=None,ik_goal_z=None)
        if not stopped or not stopped.startswith('unreachable pose'):return row
        t,error,base,goal,seed=self.failed
        assert error==stopped and t==self.ctrl.env.tick
        r=self.r
        previous=r.forward
        samples=[]
        def record(q):
            T,J=previous(q)
            samples.append((q.copy(),T))
            return T,J
        # Replay the same exception with the same robot base and seed. No
        # additional pose is executed, including on controller-side replay.
        with patch.object(r,'base',base),patch.object(r,'forward',record):
            try:self.original(goal,seed)
            except ValueError as exc:assert str(exc)==error
            else:raise AssertionError('changed IK termination')
        assert len(samples)==90
        angles=np.stack([q for q,_ in samples])
        dist=np.stack([angles-r.lo,r.hi-angles],axis=2)
        # Report the closest joint on the final attempted iterate. Count
        # states at the inner 0.001 rad bound, not inferred applied forces.
        last=dist[-1]
        joint,side=np.unravel_index(last.argmin(),last.shape)
        at_guard=np.isclose(dist,.001,rtol=0,atol=1.e-10).sum(0)
        T=samples[-1][1]
        row.update(ik_terminal=1,ik_iterations=len(samples),ik_joint=r.arm[joint],
            ik_side=('lower','upper')[side],ik_nearest_rad=float(last[joint,side]),
            ik_at_guard=int(at_guard[joint,side]),
            ik_clipped_joints=' '.join(r.arm[j] for j in np.flatnonzero(at_guard.sum(1))),
            ik_xyz_error_mm=float(np.linalg.norm(goal[:3,3]-T[:3,3])*1000),
            ik_rot_error_deg=float(np.degrees(Rotation.from_matrix(goal[:3,:3]@T[:3,:3].T).magnitude())),
            ik_goal_x=float(goal[0,3]),ik_goal_y=float(goal[1,3]),ik_goal_z=float(goal[2,3]))
        return row

def compare(p,net):
    port=Timeline(p,net)
    with patch.object(controller93,'predict',port.prediction):
        controller=Control(port,p.name)
        trace=TerminalIK(controller)
        try:
            with patch.object(trace.r,'solve',trace.solve):stop=play(controller)
        finally:controller.guard.close()
    assert port.step==len(port.commands['tick'])
    assert port.renders==port.predictions==len(port.frames)
    assert port.tick==read(p/'condition.json')['physical_tick']
    seq=controller.measurements
    recorded={k:np.stack([x[k] for x in seq]) for k in seq[0]}
    eq_arrays(port.ref,recorded)
    def cleaned(ev):return [{k:v for k,v in row.items() if not k.endswith('_ms')} for row in ev]
    old=read(p/'observer.json')
    new=json.loads(json.dumps(controller.events,default=lambda x:x.tolist()))
    assert cleaned(old)==cleaned(new)
    if controller.actions:
        a={k:np.stack([x[k] for x in controller.actions]) for k in controller.actions[0]}
        eq_arrays(load(p/'network.npz'),a)
    assert len(controller.actions)==len(read(p/'timing.json'))
    return dict(key=p.parent.name,group=p.name,model=int(net),images=port.renders*4,exposures=port.renders,
        native_archived=port.archived,by_digest=port.renders-port.archived,max_pose_difference=port.max_pose,
        estimates=len(seq),commands=port.step,actions=len(controller.actions),
        trials=sum(q['event']=='verified_close' for q in new),clock=port.tick,
        images_hash=digest(port.images),commands_match=1,observer_match=1,network_match=1,
        proof=sha(p/'complete.json'),source=sha(__file__),**trace.describe(stop))

def work(job):
    p,root,net=job
    output=root/p.parent.name/(p.name+'.json')
    with lock(output.with_suffix('.lock')):
        if output.exists():
            result=read(output)
            assert result['proof']==sha(p/'complete.json') and result['source']==sha(__file__) and result['model']==int(net)
            print('Cached',p.parent.name,p.name,result['exposures'],flush=True)
            return result
        start=time.monotonic()
        with open(os.devnull,'w') as stream,redirect_stdout(stream):result=compare(p,net)
        result['seconds']=time.monotonic()-start
        atomic(output,result)
        print('Replay',p.parent.name,p.name,result['exposures'],result['trials'],round(result['seconds'],1),flush=True)
        return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dev',action='store_true',help='replay the gpilot quartet with cached q0, for a CPU check')
    p.add_argument('-j',type=int,default=4)
    a=p.parse_args()
    if a.dev:
        paths=[Z/'dev/gpilot/tr00'/g for g in GROUPS]
        dest=Z/'dev/gpilot/audit/replay_ik'
    else:
        assert SENSOR.is_socket() and read(Z/'progress.json')['n']==80
        assert len(read(Z/'summary/episodes.json'))==80
        paths=[Z/'formal'/r['id']/g for r in read(Z/'placements.json')['rows'] for g in GROUPS]
        dest=Z/'rerender'
    assert all((p/'complete.json').exists() for p in paths)
    with ProcessPoolExecutor(a.j) as pool:
        results=list(pool.map(work,[(p,dest,not a.dev) for p in paths]))
    table(dest.parent/('rerender.csv' if a.dev else 'summary/rerender.csv'),results)
    print('Checked',len(results),'episodes',sum(r['exposures'] for r in results),
          'exposures',sum(r['commands'] for r in results),'commands',flush=True)
if __name__=='__main__':main()

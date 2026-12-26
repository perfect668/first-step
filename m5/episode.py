"""One simulation and one clock per roll-out. No snapshot injection."""
import argparse
import time
from pathlib import Path
import numpy as np
from simulation import config, reset, stable, stability
from geometry import load_scene
from assess import save, target
from cloth import Grip, flags, digest
from motion import Kinematics, OPEN, CLOSED, HZ, STRIDE
import policy

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent/'m4'/'evidence'/'S0.npz'


class Episode:
    def __init__(self,out,shift=0):
        self.out = Path(out)
        self.out.mkdir(parents=True,exist_ok=False)
        c = self.cfg = config()
        c['blanket']['center'][1] += shift/1000.
        save(self.out/'config.json',c)
        self.kin = Kinematics(c)
        from screen import Entry
        self.guard = Entry(c,self.kin)
        self.last = self.kin.at
        self.grip = Grip.empty(self.last.tip,OPEN)
        self.events, self.states, self.rows = [], {}, []
        self.region = target(c,load_scene(c)[1])
        self.env = e = reset(c,record=True)
        np.savez(self.out/'settling0.npz',q=e.history[0][-61:],v=e.history[1][-61:])
        del e.history
        self.w = w = e.world
        self.free = flags(w).numpy().copy()
        self.before = w.target.numpy().copy()
        self.static = w.positions()[e.n:].copy()
        assert e.n==1891 and e.tick==1440 and e.passed and c['blanket']['hz']==HZ
        assert (self.free[:e.n]&1).all() and len(self.before)==len(self.free)
        with np.load(BASELINE) as ref:
            for name in ('faces','head','foot','near','far','pinned'):
                np.testing.assert_array_equal(e.mesh[name],ref[name])
            np.testing.assert_allclose(e.mesh['rest'],ref['rest']+[0.,shift*.001,0.],atol=1.e-7)
            self.q,self.v = e.observe()
            self.note('reset',shift_mm=shift,n=e.n,world_n=len(self.free),
                      near_mid=self.q[1271],ref_mid=ref['q'][1271],
                      reference_delta_mm=float(np.max(np.linalg.norm(self.q-ref['q'],axis=1))*1000),
                      static_hash=digest(self.static,self.free[e.n:],self.before[e.n:]))
        np.savez(self.out/'mesh.npz',**e.mesh)
        self.sample('S0',self.last)
        self.score('S0',e.check,e.passed,0)
        print('ready',self.events[0]['reference_delta_mm'],flush=True)

    def note(self,event,**info):
        self.events.append(dict(tick=self.env.tick,event=event,**info))

    def sample(self,phase,cmd):
        w,e = self.w,self.env
        a = flags(w).numpy()
        actual = np.flatnonzero((a[:e.n]&1)==0)
        if not (np.array_equal(actual,np.sort(self.grip.ids)) and np.array_equal(a[e.n:],self.free[e.n:])):
            raise AssertionError(('wrong flags',actual))
        err = 0.
        if len(actual):
            err = float(abs(self.q[actual]-self.grip.target()).max())
            if err>2.e-6:
                raise ValueError(('pin drift',err))
        ids = np.full(2,-1,np.int32)
        pts = np.full((2,3),np.nan,np.float32)
        ids[:len(actual)] = actual
        pts[:len(actual)] = self.q[actual]
        self.rows.append((e.tick,phase,cmd.j,cmd.gap,cmd.tip,cmd.requested,len(actual),err,ids,pts,self.q,self.v))

    def close(self):
        g = self.grip
        from pinch import capture
        grasp = capture(g,self.q,self.env.mesh)
        if len(g.ids):
            g.bind(self.w,self.free)
        self.note('close',**g.state(),**grasp,world_m=self.q[g.ids])
        print('close',self.env.tick,g.ids,g.local,flush=True)

    def release(self):
        g,w = self.grip,self.w
        self.note('release',**g.state(),world_m=self.q[g.ids],first_open_tick=self.env.tick+1)
        a = flags(w).numpy().copy()
        a[g.ids] = self.free[g.ids]
        for i in g.ids:
            w.target[int(i)].copy_(self.before[i])
        flags(w).copy_(a)
        self.grip = Grip.empty(g.T,g.width)
        self.check_free()
        self.note('freed',ids=g.ids,static_hash=digest(self.static,a[self.env.n:],w.target.numpy()[self.env.n:]))

    def check_free(self):
        w,n = self.w,self.env.n
        assert np.array_equal(flags(w).numpy(),self.free)
        assert np.array_equal(w.target.numpy()[n:],self.before[n:])
        assert np.array_equal(w.positions()[n:],self.static)

    def fraction(self):
        from score import Rays
        import os
        if not hasattr(self,'rays'):
            self.rays = Rays(Path(os.environ['M5_LIB'])/'vertical.so')
        count,_ = self.rays.project(self.q[None],self.env.mesh['faces'],self.region)
        return float(count[0]/len(self.region.z))

    def play(self,phase,commands,close=False,release=False,until=None):
        start = self.env.tick
        if release:
            self.release()
        for step in commands:
            for cmd in self.kin.ticks(self.last,step):
                g = self.grip
                g.T,g.width = cmd.tip,cmd.gap
                if len(g.ids):
                    assert abs(cmd.gap-CLOSED)<1e-9
                    g.drive(self.w)
                self.env.advance()
                self.q,self.v = self.env.observe()
                if close and abs(g.width-CLOSED)<1.e-10:
                    self.close()
                    close = False
                self.sample(phase,cmd)
            self.last = step
            if until is not None and until(self):
                break
        assert not close
        self.note('stage',phase=phase,first=start+1)
        print(phase,self.env.tick,self.last.tip[:3,3].round(4),flush=True)

    def score(self,name,window,passed,wait):
        self.check_free()
        result = self.region.result(self.q,self.env.mesh['faces'])
        self.states[name] = dict(tick=self.env.tick,window=window,stable=passed,
                                 wait_ticks=wait,target=result)
        print(name,self.env.tick,result['fraction'],passed,flush=True)
        self.note('state',name=name,**{k:v for k,v in self.states[name].items() if k!='tick'})

    def settle(self,name):
        cfg = self.cfg['settling']
        start = self.env.tick
        n = cfg['window']
        for wait in range(STRIDE,cfg['timeout']+1,STRIDE):
            for cmd in self.kin.ticks(self.last,self.last):
                self.env.advance()
                self.q,self.v = self.env.observe()
                self.sample('settle_'+name,cmd)
            if wait>=n:
                data = self.rows[-n-1:]
                window = stability(np.stack([x[-2] for x in data]),np.stack([x[-1] for x in data]))
                if stable(window,self.cfg):
                    break
        self.note('stage',phase='settle_'+name,first=start+1)
        self.score(name,window,stable(window,self.cfg),wait)

    def dump(self):
        self.guard.close()
        save(self.out/'events.json',self.events)
        save(self.out/'states.json',self.states)
        names = ['tick','phase','j','gap','tip','goal','count','pin_error','ids','held_xyz','q','v']
        np.savez(self.out/'raw.npz',**{k:np.stack(a) for k,a in zip(names,zip(*self.rows))})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('mode',choices=['miss','short','full'])
    p.add_argument('--shift',type=int,default=0)
    args = p.parse_args()
    started = time.time()
    s = Episode(args.out,args.shift)
    try:
        if args.mode=='full':
            policy.full(s)
        else:
            policy.test_policy(s,args.mode=='miss')
    except ValueError as err:
        s.note('stopped',reason=str(err))
        if not args.shift:
            raise
        print('development check stopped',err,flush=True)
    finally:
        s.dump()
    print('elapsed',round(time.time()-started,2),flush=True)

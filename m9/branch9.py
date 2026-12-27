"""M9.1 diagnostic only. Exact replay up to an old S1, then an isolated pinch.
The only intervention is the observation used for scanning and tracking.
Never launched for the reserved M9 cases. No controller uses a past frame.
"""
from pathlib import Path
import time,os,sys,subprocess,multiprocessing as mp
import numpy as np
from common9 import N,O,Z,read,sha,dump,digest,load,DEVELOPMENT
from common7 import spec
from queue9 import atomic,lock,DRAIN,stamp,note
from trial9 import finish,run

KEYS=('tr00',)+tuple('ab%02d'%i for i in range(6))
SOURCE={'tr00':3720,'ab01':3585,'ab02':3670,'ab03':4255,'ab04':3615,'ab05':4055}
ROOT=Z/'dev/m91'
MODES=('RGB','oracle')
def startfile(key):
    assert key in SOURCE
    return O/'teacher'/key if key=='tr00' else O/'formal'/key/'B'

def path(stage,key,mode):
    assert key in KEYS and stage in ('first','again') and mode in MODES
    if stage=='first' and mode=='RGB':
        if key in DEVELOPMENT:return Z/'dev/first/normal'/key/'C'
        return ROOT/'base'/key/'C'
    if stage=='again':assert key in SOURCE
    return ROOT/stage/key/mode

def replay(body,key):
    # Generate every previous physics step. Never set live positions from disk.
    from motion import Command
    p=startfile(key)
    frames=load(p/'frames.npz')
    states=read(p/'states.json')
    events=read(p/'events.json')
    ticks=lambda k:{a['tick'] for a in events if a['event']==k}
    end=states['S1']['tick']
    assert end==SOURCE[key] and end%5==0
    last=end-states['S1']['wait_ticks']
    assert last>1440
    for j,t in enumerate(frames['tick']):
        if not j:continue
        if t>last:break
        assert t==body.env.tick+5
        cmd=Command(frames['j'][j],float(frames['gap'][j]),frames['tip'][j],frames['goal'][j])
        phase=str(frames['phase'][j])
        if body.start is None or phase!=body.phase:
            body.close_stage()
            body.phase=phase
            body.start=body.env.tick
        body.tick_step(phase,cmd,t in ticks('close'),t-5 in ticks('release'))
    body.close_stage()
    assert body.env.tick==last and phase=='stand_by'
    body.settle('S1')
    assert body.env.tick==end and not len(body.grip.ids)
    assert body.states['S1']['window']==states['S1']['window']
    n=end-1440+1
    values={}
    for name,idx in [('tick',0),('phase',1),('j',2),('gap',3),('tip',4),('goal',5),
                     ('count',6),('ids',8),('q',10),('v',11)]:
        a=np.stack([r[idx] for r in body.rows[::5]])
        b=frames[name][:len(a)]
        np.testing.assert_array_equal(a,b,err_msg='replay '+name)
        if name!='phase':values[name]=digest(a)
    motion=load(p/'motion.npz')
    for name,idx in [('tick',0),('phase',1),('j',2),('gap',3),('tip',4),('ids',8)]:
        np.testing.assert_array_equal(np.stack([r[idx] for r in body.rows]),motion[name][:n],
                                      err_msg='120 Hz '+name)
    q=np.stack([r[10] for r in body.rows])
    if (p/'raw.npz').is_file():
        with np.load(p/'raw.npz') as z:ref=z['q'][:n]
        source='raw.npz'
    else:
        from clock7 import unpack
        ref=unpack(p/'q120.zst')[:n]
        source='q120.zst'
    np.testing.assert_array_equal(q,ref)
    return dict(source=str(p),t=end,n120=n,n24=len(a),frames24=values,positions120=digest(q),
            episode_files={k:sha(p/k) for k in ('frames.npz','motion.npz','events.json','states.json',source)})

def branch_control(pipe,seed,out,stage,mode,tick,last):
    from control9 import Control,Channel,policy
    from cloth import Grip
    from regrasp import cover
    class Closed(Exception):pass
    class Local(Control):
        def sense(self):
            self.visual=(mode=='RGB' or self.context.endswith('_measurement'))
            super().sense()
        def play(self,phase,*args,**opts):
            super().play(phase,*args,**opts)
            if phase in ('close','reclose'):raise Closed
    s=Local(Channel(pipe),True,False,seed,True)
    if stage=='again':
        assert tick>1440
        s.env.tick=tick
        s.kin.at=s.last=last
        s.kin.mount(last.j[:4])
        s.grip=Grip.empty(last.tip,last.gap)
        # Control.initial is used only by MPPI (disabled here).
        s.initial=s.env.mesh['rest'].copy()
        s.context='S1'
    else:assert tick==1440
    reason=None
    try:
        if stage=='first':policy.first_pick(s)
        else:cover(s)
        raise AssertionError('must stop at closure')
    except Closed:pass
    except ValueError as err:
        reason=str(err)
        s.note('stopped',reason=reason)
    assert not s.actions and not s.timing and not s.opened_planner
    s.save(out)
    pipe.send(('end',s.env.tick,reason))
    pipe.close()

def isolated(out,stage,key,mode):
    start=time.time()
    from body9 import Body
    class Diagnostic(Body):
        active=False
        def tick_step(self,phase,cmd,close,release):
            super().tick_step(phase,cmd,close,release)
            if self.active and close:
                # Both branches judge the closed jaw from the current RGB.
                self.visual=True
    record=spec(key)
    np.random.seed(record['seed'])
    b=Diagnostic(out,record,mode=='RGB',False)
    comparison=replay(b,key) if stage=='again' else None
    b.active=True
    t=b.env.tick
    start_hash=digest(b.q,b.v,b.last.j,b.last.tip,b.last.gap,b.grip.ids)
    dump(out/'prefix.json',dict(tick=t,start=start_hash,replay=comparison))
    note('BRANCH',key,stage,mode,t,start_hash)
    ctx=mp.get_context('spawn')
    p,c=ctx.Pipe(duplex=True)
    child=ctx.Process(target=branch_control,args=(c,record['seed'],out,stage,mode,t,b.last))
    child.start();c.close()
    try:b.serve(p)
    finally:
        p.close()
        child.join(20)
        if child.is_alive():
            child.terminate()
            child.join()
    assert child.exitcode==0
    b.save()
    dump(out/'condition.json',dict(scene=record,stage=stage,diagnostic=mode,start=t,
                  closure_estimate='current RGB',physical_tick=b.env.tick,initial_stable=b.env.passed))
    atomic(out/'executed.json',dict(start=start,end=time.time(),seal=None,wall_s=time.time()-start))
    finish(out)

def check(stage,key,mode):
    p=path(stage,key,mode)
    done=read(p/'complete.json')
    assert all(sha(p/k)==h for k,h in done['files'].items()),p
    if stage=='first' and mode=='RGB':
        if key in DEVELOPMENT:
            old=read(Z/'freeze.json')['old_checks']['old'][key]['C']
            assert sha(p/'complete.json')==old['receipt']
        c=read(p/'condition.json')
        assert c['scene']==spec(key) and c['group']=='C' and not c['disturb'] and c['started_empty']
    else:
        c=read(p/'condition.json')
        assert c['diagnostic']==mode and c['scene']==spec(key)
        obs=[v for v in read(p/'observer.json') if v['event']=='observation']
        assert obs and all(bool(v['rgb'])==(mode=='RGB' or v['context'].endswith('_measurement')) for v in obs)
        assert not read(p/'timing.json')
        assert not done['result']['passed']
    return done

def worker(stage,key,mode):
    out=path(stage,key,mode)
    with lock(out.with_name(out.name+'.lock')):
        if not (out/'complete.json').is_file():
            assert key not in DEVELOPMENT or mode!='RGB' or stage!='first'
            if (out/'executed.json').is_file():finish(out)
            elif out.exists():raise RuntimeError(f'incomplete {out}, inspect before recovery')
            elif time.time()>=DRAIN:raise RuntimeError('deadline')
            elif stage=='first' and mode=='RGB':run(out,spec(key),'C',False,True)
            else:isolated(out,stage,key,mode)
        d=check(stage,key,mode)
        note('VERIFIED',stage,key,mode,round(d['wall_s'],2),d['result']['closed'])

def jobs(phase):
    # A small pilot checks both the S0 and S1 forks, using two existing
    # RGB runs only once. Only after its audit run the other cases.
    assert phase in ('pilot','rest','all')
    for key in ('tr00','ab01','ab00','ab02','ab03','ab04','ab05'):
        if phase!='all' and (key in ('tr00','ab01'))!=(phase=='pilot'):continue
        for stage in (('first','again') if key in SOURCE else ('first',)):
            for mode in MODES:yield (stage,key,mode)

def series(phase):
    from freeze9 import verify
    from diary9 import update
    assert verify()==read(Z/'completed_m9.json')['seal']
    if phase=='rest':
        assert all((path(*code)/'complete.json').is_file() for code in jobs('pilot'))
    problem=[]
    with lock(ROOT/'diagnostics.lock'):
        for code in jobs(phase):
            if time.time()+120>=DRAIN:break
            update(running='/'.join(code))
            ret=subprocess.call([sys.executable,'-Bu',__file__,'one',*code])
            if ret:problem.append(code)
            update(issues=problem)
        note('BRANCHES END',phase,problem)
        if problem:raise SystemExit(2)

if __name__=='__main__':
    if sys.argv[1]=='one':worker(*sys.argv[2:])
    else:series(sys.argv[1])

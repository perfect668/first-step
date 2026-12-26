"""Counterfactuals from an identical live pre-release state, after all A/B scores are sealed."""
from pathlib import Path
import os
import sys
import numpy as np
from assess import save
from checks import check
from paths import advance
from motion import Kinematics
from lock6 import read,keep
from paired import NAMES
from planner6 import evidence
from run6 import Trial
import policy


class Done(Exception):
    pass


class Branch(Trial):
    def settle(self,name):
        super().settle(name)
        if name==self.stop_at:
            raise Done


def load(p):
    with np.load(p) as f:
        return {k:f[k] for k in f}


def select(folder,key):
    """Predeclared final five decisions. Prefer forecast/settlement sign reversals."""
    b = folder/'B'
    path = b/'decisions.npz'
    if not path.exists():
        return None
    stage = 0 if key=='S1' else 1
    events = read(b/'events.json')
    releases = [e for e in events if e['event']=='release']
    if stage>=len(releases):
        return None
    release = releases[stage]['tick']
    d = load(path)
    a = read(folder/'A/scores.json').get(key)
    actual = read(b/'scores.json').get(key)
    regions = ('right_thigh','other_calf','left_thigh','trunk')
    maximum = lambda r:max(r[k]['exposed'] or 0 for k in regions)
    denom = np.asarray(read(b/'planner.json')['denominators'])
    options = []
    for i in np.flatnonzero((d['tick']>=release-25)&(d['tick']<release)):
        if d['reason'][i] or d['failed'][i] or d['error'][i,-2:].any():
            continue
        if np.linalg.norm(d['weighted'][i,0])<1.e-10:
            continue
        C = d['covered'][i,-2:,-1]/9400.
        L = (d['lost'][i,-2:,-1]/np.where(denom,denom,np.inf)).max(1)
        target = C if stage==0 else 1-C
        delta = float(target[1]-target[0])
        loss = float(L[1]-L[0])
        reversal = False
        if a and actual:
            diff = (actual['right_calf']['fraction']-a['right_calf']['fraction'])*(1 if stage==0 else -1)
            reversal = bool((delta<0 and diff>0) or (loss<0 and maximum(actual)>maximum(a)))
        rank = 3 if reversal else (2 if delta<0 else (1 if loss<0 else 0))
        options.append(dict(tick=int(d['tick'][i]),row=int(i),release=release,
                    offset=int(d['tick'][i]-release),priority=rank,delta_target=delta,delta_loss=loss,
                    reference_points=int(d['covered'][i,-2,-1]),mixed_points=int(d['covered'][i,-1,-1])))
    if not options:
        return None
    return dict(chosen=max(options,key=lambda x:(x['priority'],x['tick'])),options=options)


def single_move_prediction(s,path,idx,source,selection,dest):
    """Post hoc. Re-predict the two intervention policies, changing only the first noise."""
    from worlds import Snapshot
    from roll6 import Forward,Clock
    from smoke import snapshot
    d = load(source/'decisions.npz')
    j = selection['row']
    assert s.env.tick==d['tick'][j]
    cfg = read(source/'planner.json')['params']
    model = Forward(s.cfg,s.env.mesh,np.load(source/'raw.npz')['q'][0],dict(cfg,batch=1))
    start = evidence(s)
    try:
        obs = Snapshot.live(s,path.steps[idx].phase)
        # Match the online graph's initial capture, before restoring the fork.
        model.warm(snapshot(source,int(d['tick'][0])))
        noise = np.zeros((2,cfg['H'],3))
        noise[1,0] = d['weighted'][j,0]
        rec = model.evaluate(obs,path,idx,noise,[[0],[1]],Clock())
        assert start==evidence(s)
        # Exact equality with the logged zero-noise H-step trajectory and the
        # first endpoint of the logged weighted trajectory are independent checks.
        q = np.load(source/'predicted_q.npy',mmap_mode='r')
        np.testing.assert_array_equal(q[j,-2],rec['q'][0])
        np.testing.assert_array_equal(q[j,-1,0],rec['q'][1,0])
        np.testing.assert_array_equal(rec['covered'][0],d['covered'][j,-2])
        np.savez_compressed(dest/'single_move.npz',**rec)
    finally:
        model.checker.close()


def fork_state(s):
    # Cross-world equality uses the solver's documented active contacts. The old
    # within-world hash also includes spare slots and work arrays. Keep both.
    from cloth import digest
    info = evidence(s)
    full = info.pop('contact')
    w = s.env.world
    h = w.contact_history
    active = w.contact_snapshot()
    slots = h.rows.numpy()[:int(h.control.numpy()[1])]
    slots = slots[slots>=0]
    keys = h.keys.numpy()[:,slots].T
    order = np.lexsort((keys[:,1],keys[:,0]))
    slots = slots[order]
    for name in ('keys','weights','ids','data'):
        active['mesh_'+name] = getattr(h,name).numpy()[:,slots].T
    active['mesh_state'] = h.state.numpy()[slots]
    info['active_count'] = len(slots)
    info['contact'] = {k:digest(v) for k,v in active.items()}
    info['ids'] = s.grip.ids.tolist()
    raw = {k:digest(getattr(h,k).numpy()) for k in
           ('control','rows','seen','state','previous','numeric_counts','corner_masks','ids','keys','data','weights')}
    raw['aggregate'] = full
    raw['slots'] = digest(slots)
    np.savez_compressed(s.out/'active.npz',**active)
    return info,raw


class Replay:
    def __init__(self,s,folder,selected,corrected):
        self.k = Kinematics(s.cfg)
        self.source = folder
        self.choice = selected['chosen']
        self.corrected = corrected
        self.rec = load(folder/'raw.npz')
        self.controller = load(folder/'decisions.npz')
        self.at_fork = None

    def decide(self,s,path,idx,build):
        tick = s.env.tick
        fork = self.choice['tick']
        j = tick-1440
        d = self.rec
        step = path.steps[idx]
        if tick<fork:
            # Re-integrate every physical step with the actual previously issued joint commands.
            # q and v are read only for verification, never written to the world.
            i = j+5
            assert d['phase'][i]==step.phase
            cmd = self.k.fk(d['j'][i],d['gap'][i],d['goal'][i])
            np.testing.assert_array_equal(cmd.tip,d['tip'][i])
        else:
            eps = np.zeros(3)
            if tick==fork:
                names = ['tick','phase','j','gap','tip','goal','count','pin_error','ids','held_xyz','q','v']
                for name,v in zip(names,zip(*s.rows)):
                    np.testing.assert_array_equal(np.stack(v),d[name][:j+1],err_msg=name)
                self.at_fork,self.buffers = fork_state(s)
                if self.corrected:
                    eps = self.controller['weighted'][self.choice['row'],0]
                else:
                    single_move_prediction(s,path,idx,self.source,self.choice,s.out.parent)
            cmd = advance(self.k,s.last,step,eps)
            if tick==fork and self.corrected:
                np.testing.assert_allclose(cmd.j,d['j'][j+5],atol=2.e-10,rtol=0.)
        return cmd,dict(tick=tick,phase=step.phase,feedback_ms=0.,total_ms=0.)

    def finish(self,out):
        assert self.at_fork
        save(out/'fork.json',dict(selection=self.choice,corrected=self.corrected,
                                  prefix_state=self.at_fork,buffer_hashes=self.buffers))


def execute(source,dest,shift,key,selection,corrected):
    s = Branch(dest,shift,'zero')
    s.stop_at = key
    s.controller = Replay(s,source,selection,corrected)
    try:
        policy.full(s)
    except Done:
        pass
    except ValueError as exc:
        s.note('stopped',reason=str(exc))
    s.dump()
    # Truncated S1 branches intentionally stop before the second approach.
    info = check(dest,Path(os.environ['M5_LIB']))
    reason = info['reasons']
    if key=='S1':
        reason = [v for v in reason if v not in ('two effective pinches and releases required',
                                                 'S2 not reached or coverage low')]
    audit = read(dest/'fork.json')
    states = read(dest/'states.json')
    score = read(dest/'scores.json').get(key)
    ev = read(dest/'events.json')
    releases = [r for r in ev if r['event']=='release']
    count = np.load(dest/'coverage.npz')['count']
    idx = 0 if key=='S1' else 1
    r = releases[idx]['tick']-1440 if idx<len(releases) else None
    return dict(**audit,reasons=reason,state=states.get(key),score=score,
                release_points=int(count[r]) if r is not None else None,
                after25_points=int(count[r+25]) if r is not None and r+25<len(count) else None)


def pair(root,case,shift,key):
    base = root/case
    if not read(base/'pair.json')['comparable']:
        return
    selection = select(base,key)
    if selection is None:
        print(case,key,'no valid comparison at release',flush=True)
        return
    primary = root/'diagnostics'/case/key
    run_fork(base,case,shift,key,selection,primary,False)
    # Evaluate every eligible time in the same pre-release interval. Preserve
    # the original choice as the highlighted example, without selecting on
    # outcomes of the two interventions.
    for option in selection['options']:
        if option['row']==selection['chosen']['row']:
            continue
        path = primary/('t'+str(option['tick']))
        run_fork(base,case,shift,key,dict(selection,chosen=option),path,True)


def run_fork(base,case,shift,key,selection,output,compact):
    if (output/'fork_pair.json').exists():
        assert read(output/'choice.json')==selection
        print('Verified output exists',case,key,selection['chosen']['tick'],flush=True)
        return
    output.mkdir(exist_ok=True,parents=True)
    keep(output/'choice.json',selection)
    data = {}
    for label,corrected in [('rule_first',False),('mppi_first',True)]:
        dest = output/label
        if dest.exists():
            raise FileExistsError('Retain incomplete diagnostic separately before restart: '+str(dest))
        if compact:
            from tempfile import TemporaryDirectory
            from shutil import copyfile
            from suffix6 import store_fork
            with TemporaryDirectory(dir=output) as temp:
                folder = Path(temp)/label
                data[label] = execute(base/'B',folder,shift,key,selection,corrected)
                store_fork(folder,dest,base/'B/raw.npz',selection['chosen']['tick'])
                if not corrected:
                    copyfile(folder.parent/'single_move.npz',output/'single_move.npz')
        else:
            data[label] = execute(base/'B',dest,shift,key,selection,corrected)
    a,b = [load(output/name/'active.npz') for name in ('rule_first','mppi_first')]
    for field in a:
        np.testing.assert_array_equal(a[field],b[field],err_msg=field)
    assert data['rule_first']['prefix_state']==data['mppi_first']['prefix_state']
    save(output/'fork_pair.json',data)
    print('FORK',case,key,selection['chosen'],[r['score']['right_calf']['covered'] if r['score']
                                            else None for r in data.values()],flush=True)


if __name__=='__main__':
    root = Path(sys.argv[1])
    trials = read(root/'runs.json')
    assert len(trials)==10 and all('result' in trial for trial in trials)
    for shift,name in NAMES.items():
        if len(sys.argv)>2 and name not in sys.argv[2:]:
            continue
        for key in ('S1','S2'):
            pair(root,name,shift,key)

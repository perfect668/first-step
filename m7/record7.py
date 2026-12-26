"""One row per control command. Compact training views retain all control frames."""
import os
from pathlib import Path
import numpy as np
from common7 import read,dump,sha,load,digest,STAGES,LENGTHS,PROTECT
from summary6 import local_measurements
from capture6 import trace as capture
from checks import check


def dataset(out,d):
    # phase in the simulator refers to the interval just completed, hence i+5.
    tick = d['tick']
    ix = np.arange(0,len(tick)-1,5)
    active = np.isin(d['phase'][ix+5],STAGES)
    ix = ix[active]
    if not len(ix):
        return dict(samples=0)
    phase = d['phase'][ix+5]
    np.testing.assert_array_equal(tick[ix+5],tick[ix]+5)
    assert (d['count'][ix]>0).all()
    cursor = np.array([int(np.sum(phase[:i]==p)) for i,p in enumerate(phase)])
    assert all(0<=i<LENGTHS[STAGES.index(p)] for p,i in zip(phase,cursor))
    # No future pose or command enters observation(). Store the two sides explicitly.
    step = d['goal'][ix+5,:3,3]-d['tip'][ix,:3,3]
    actual = d['tip'][ix+5,:3,3]-d['tip'][ix,:3,3]
    diff = np.linalg.norm(actual-step,axis=1)
    assert diff.max()<1.e-7
    data = dict(frame=ix//5,tick=tick[ix],end=tick[ix+5],phase=phase,cursor=cursor,
                tip=d['tip'][ix],gap=d['gap'][ix],j=d['j'][ix],ids=d['ids'][ix],
                command=d['goal'][ix+5],reached=d['tip'][ix+5],delta=step,actual=actual)
    np.savez_compressed(out/'steps.npz',**data)
    return dict(samples=len(ix),command_fk_max_m=float(diff.max()),
                per_stage={p:int((phase==p).sum()) for p in STAGES})


def archive(out,keep_raw):
    d = load(out/'raw.npz')
    assert (len(d['tick'])-1)%5==0
    stats = dataset(out,d)
    # A 24 Hz view covers the entire episode, including release and settling.
    view = {k:v[::5] for k,v in d.items()}
    np.savez_compressed(out/'frames.npz',**view)
    stats.update(first=1440,last=int(view['tick'][-1]),stride=5,
                 frames=len(view['tick']),source=sha(out/'raw.npz'),full_raw=keep_raw,
                 camera=read(out/'config.json')['cameras']['proposed'],hz=120)
    stats['frames_sha256'] = sha(out/'frames.npz')
    motion = {k:v for k,v in d.items() if k not in ('q','v')}
    np.savez_compressed(out/'motion.npz',**motion)
    for path,expected in [('frames.npz',view),('motion.npz',motion)]:
        for k,v in load(out/path).items():
            np.testing.assert_array_equal(v,expected[k])
    img = np.column_stack([np.arange(len(view['tick'])),view['tick'],view['tick']/120.])
    np.savetxt(out/'time.csv',img,fmt=['%d','%d','%.9f'],delimiter=',',
               header='frame,tick,clock_seconds',comments='')
    dump(out/'record.json',stats)
    return stats


def finish(out,record,group,keep_raw):
    result = check(out,Path(os.environ['M5_LIB']))
    # Post-run, with the original closed-jaw box. No capture intervention.
    caps = capture(out,out,record['id'],group)
    dump(out/'capture.json',caps)
    stats,trace = local_measurements(out)
    dump(out/'local.json',stats)
    np.savez_compressed(out/'local.npz',**trace)
    masks = load(out/'masks.npz')
    init = read(out/'initial.json')
    init['masks'] = digest(*(masks[key][0] for key in sorted(masks) if key.endswith('_covered')))
    dump(out/'initial.json',init)
    samples = archive(out,keep_raw)
    if not keep_raw:
        from clock7 import store_positions
        with np.load(out/'raw.npz') as raw:
            store_positions(out,raw['q'])
        # Full-rate positions and arm/hand state retained losslessly. The
        # 24 Hz training view also retains measured velocities.
        (out/'raw.npz').unlink()
    print('RECORDED',group,record['id'],samples['samples'],result['passed'],result['reasons'],flush=True)

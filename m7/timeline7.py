"""Exposure, availability and action clocks for offline sensor acquisition."""
from pathlib import Path
import numpy as np
from common7 import read,dump,sha,digest,load,table,STAGES


def schedule(cfg,mode,first,last,ticks=None):
    lo,hi = (first,last) if ticks is None else ticks
    if not first<=lo<=hi<=last:
        raise ValueError((first,last,lo,hi))
    streams = {}
    hz = cfg['clock_hz']
    step = hz//cfg['control_hz']
    control = np.arange(first,last+1,step)
    control = control[(control>=lo)&(control<=hi)]
    # native t = n/f + offset. Expose at the nearest physics sample, never
    # before that sample exists. PTS in the movie is local to the stream.
    for name,d in cfg['devices'].items():
        if not d['enabled']:
            continue
        for kind in ['rgb','depth']:
            key = name+'_'+kind
            op = d[kind]
            if mode=='control':
                fps,seq,when = cfg['control_hz'],control//step,control/hz
                latency = 0.
            elif mode=='native':
                fps = op['fps']
                if not 0<fps<=hz:
                    raise ValueError(f'{key}: frame rate cannot exceed the physics rate')
                offset,latency = op['time_offset_s'],op['latency_s']
                start = int(np.ceil((lo/hz-offset)*fps-1.e-9))
                stop = int(np.floor((hi/hz-offset)*fps+1.e-9))
                seq = np.arange(start,stop+1)
                when = seq/fps+offset
            else:
                raise ValueError(mode)
            tick = np.floor(when*hz+.5).astype('i8')
            assert len(tick)>0 and (np.diff(tick)>0).all() and lo<=tick[0] and tick[-1]<=hi
            streams[key] = dict(tick=tick,fps=fps,stamp=when,source_frame=seq,
                                arrival=np.maximum(when+latency,tick/hz))
    use = np.unique(np.concatenate([s['tick'] for s in streams.values()]))
    for s in streams.values():
        s['state'] = np.searchsorted(use,s['tick'])
        np.testing.assert_array_equal(use[s['state']],s['tick'])
    return streams,use,control


def timeline(dest,streams,use,control,clock):
    frames,controls,summary = [],[],{}
    for name,s in streams.items():
        for i,t in enumerate(s['tick']):
            frames.append(dict(stream=name,frame=i,source_frame=s['source_frame'][i],state=s['state'][i],
                tick=t,timestamp_s=s['stamp'][i],state_time_s=t/clock,arrival_s=s['arrival'][i],
                quantization_s=t/clock-s['stamp'][i]))
        missing = int(s['source_frame'][-1]-s['source_frame'][0]+1-len(s['tick']))
        summary[name] = dict(fps=s['fps'],expected=len(s['tick']),missing=missing,
            clock_error_max_s=float(np.max(abs(s['tick']/clock-s['stamp']))))
    for t in control:
        row = dict(tick=t,timestamp_s=t/clock)
        for name,s in streams.items():
            k = int(np.searchsorted(s['arrival'],t/clock+1.e-12,'right')-1)
            row[name+'_frame'] = k
            row[name+'_missing'] = int(k<0)
            if k>=0:
                assert s['tick'][k]<=t and s['arrival'][k]<=t/clock+1.e-12
                row[name+'_tick'] = int(s['tick'][k])
                row[name+'_age_s'] = t/clock-s['stamp'][k]
                row[name+'_source_frame'] = int(s['source_frame'][k])
        controls.append(row)
    for name,item in summary.items():
        ages = [r[name+'_age_s'] for r in controls if not r[name+'_missing']]
        item.update(controls=len(controls),missing_at_control=len(controls)-len(ages),
                    max_age_s=max(ages,default=None),mean_age_s=float(np.mean(ages)) if ages else None)
    table(dest/'frames.csv',frames)
    table(dest/'available.csv',controls,fields=None if controls else ['tick','timestamp_s'])
    np.savez_compressed(dest/'index.npz',tick=use,control=control,
        **{n+'_'+k:v for n,s in streams.items() for k,v in s.items()})
    return summary


def positions(source,ticks):
    info = read(source/'record.json')
    ia = ticks-info['first']
    if (ia%5==0).all():
        with np.load(source/'frames.npz') as f:
            np.testing.assert_array_equal(ticks,f['tick'][ia//5])
            return f['q'][ia//5]
    if (source/'raw.npz').is_file():
        with np.load(source/'raw.npz') as f:
            np.testing.assert_array_equal(ticks,f['tick'][ia])
            return f['q'][ia]
    from clock7 import unpack
    q = unpack(source/'q120.zst')
    assert digest(q)==read(source/'q120.json')['raw_sha256']
    return q[ia]


def labels(src,out,ticks):
    meta = read(src/'record.json')
    assert meta['frames_sha256']==sha(src/'frames.npz')
    motion = load(src/'motion.npz')
    sel = ticks-meta['first']
    np.testing.assert_array_equal(motion['tick'],np.arange(meta['first'],meta['last']+1))
    np.testing.assert_array_equal(motion['tick'][sel],ticks)
    q = positions(src,ticks)
    assert q.shape==(len(ticks),1891,3) and np.isfinite(q).all()
    m = {k:v[sel] for k,v in motion.items()}
    # Completed phase & target are kept unchanged. Explicit future fields
    # are labels only, never observations. Non-control exposures have no new
    # command. The last view of a slice can have a next step in the source.
    valid = (sel%5==0)&(ticks+5<=meta['last'])
    later = sel[valid]+5
    m['has_next'] = valid
    m['terminal'] = ticks==meta['last']
    m['control'] = sel%5==0
    m['action_end'] = np.where(valid,ticks+5,-1)
    m['phase_next'] = np.full(m['phase'].shape,'',m['phase'].dtype)
    m['phase_next'][valid] = motion['phase'][later]
    for k,raw in [('command','goal'),('reached','tip')]:
        m[k] = np.full_like(m['tip'],np.nan)
        m[k][valid] = motion[raw][later]
    m['delta'] = m['command'][:,:3,3]-m['tip'][:,:3,3]
    m['actual'] = m['reached'][:,:3,3]-m['tip'][:,:3,3]
    m['time_s'] = ticks/120
    m['six_stage'] = np.isin(m['phase_next'],STAGES)
    m['motion_index'] = sel
    m['cloth_sha256'] = np.array([digest(row) for row in q])
    for file,keys in [('steps.npz',['delta','actual','phase']),('network.npz',['action','issued']),
                      ('labels.npz',['label','valid','why'])]:
        path = src/file
        if not path.is_file():
            continue
        extra = load(path)
        inter,i,j = np.intersect1d(ticks,extra['tick'],return_indices=True)
        if file=='steps.npz':
            for k in keys:
                np.testing.assert_array_equal(m[k if k!='phase' else 'phase_next'][i],extra[k][j])
        else:
            prefix = 'network' if file=='network.npz' else 'correction'
            m[prefix+'_row'] = np.full(len(ticks),-1,'i')
            m[prefix+'_row'][i] = j
            for k in keys:
                v = extra[k]
                a = np.zeros((len(ticks),*v.shape[1:]),dtype=v.dtype)
                if v.dtype.kind=='f':
                    a.fill(np.nan)
                a[i] = v[j]
                m[prefix+'_'+k] = a
    np.savez_compressed(out/'state.npz',**m)
    table(out/'state.csv',[dict(row=i,tick=int(t),time_s=t/120,phase=m['phase'][i],
          phase_next=m['phase_next'][i],action_end=int(m['action_end'][i]),terminal=int(m['terminal'][i]),
          motion_index=int(sel[i]),q=m['cloth_sha256'][i]) for i,t in enumerate(ticks)])
    return m,q

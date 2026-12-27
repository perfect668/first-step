"""Bounded read-only extraction of completed forks. Does not run EnJade."""
from pathlib import Path
import sys
from common9 import read,dump,digest,sha,load,table,Z,N,O
from branch9 import check,ROOT,jobs,path,KEYS,SOURCE,DEVELOPMENT,startfile
from pinlog9 import stats
import numpy as np

def export(phase='all'):
    root=ROOT/('diagnosis' if phase=='all' else 'check_'+phase)
    root.mkdir(parents=True,exist_ok=True)
    items=[];files=[];seen={}
    for c in jobs('pilot' if phase=='pilot' else 'all'):
        stage,key,mode=c
        p=path(*c)
        if phase=='live' and not (p/'complete.json').exists():continue
        done=check(*c)
        prefix=read(p/'prefix.json') if (p/'prefix.json').exists() else None
        init=read(p/'initial.json')
        f=load(p/'frames.npz')
        t=1440 if stage=='first' else SOURCE[key]
        j=(t-1440)//5
        assert not f['count'][j] and f['tick'][j]==t and (f['ids'][j]==-1).all()
        split=digest(*(f[k][j] for k in ('q','v','j','gap','tip','goal','ids','count')))
        rec=dict(stage=stage,key=key,mode=mode,path=p.relative_to(Z).as_posix(),start=split,
              reused=int(key in DEVELOPMENT and mode=='RGB' and stage=='first'),
              wall_s=done['wall_s'],receipt=sha(p/'complete.json'),initial=sha(p/'initial.json'))
        proof=dict(data=rec,prefix=prefix,initial=init)
        rec.update(stats(p,stage=='again',geometry=proof))
        if stage=='again':
            ref=prefix['replay']
            assert ref['t']==t and ref['n120']==t-1439 and ref['n24']==j+1
            assert ref['source']==str(startfile(key))
            rec.update(prefix_q120=ref['positions120'],n120=ref['n120'],n24=ref['n24'])
        if mode=='oracle':
            other=seen.get((stage,key))
            if phase!='live' or other:
                for k in ['initial','start','scan_tick','start_q','prefix_q120','n120','n24']:
                    assert other.get(k)==rec.get(k),(c,k)
                assert rec['scan_est']==rec['start_q'] and not rec['scan_rgb']
        else:
            assert rec['scan_rgb']
            seen[stage,key]=rec
        for name,h in {**done['files'],'complete.json':rec['receipt']}.items():
            files.append(dict(path=(p/name).relative_to(Z).as_posix(),bytes=(p/name).stat().st_size,sha256=h))
        print(*c,rec.get('edge'),rec['bound'],rec.get('predicted'),
              *(round(float(rec.get(k,-99.)),3) for k in
              ('track_mid_mm','track_normal_deg','true_shallow_mm','true_max_offset_mm')),flush=True)
        items.append(proof)
    missing=[]
    for g in 'ABC':
        p=O/'formal'/'ab00'/g/'states.json'
        if p.is_file():
            states=read(p)
            assert 'S1' not in states
            missing.append(dict(path=str(p),sha256=sha(p),states=list(states)))
    if phase!='live':assert len(missing)==3
    dump(root/'branches.json',dict(formal_sha=sha(Z/'freeze.json'),evidence=str(Z),phase=phase,
          inputs={f:sha(N/f) for f in ('branch9.py','pinlog9.py','exportbranch9.py')},
          missing_ab00_S1=missing,rows=items))
    table(root/'branches.csv',[r['data'] for r in items])
    table(root/'branch_files.csv',files)
    print('EXPORTED',root,len(files),len(items),flush=True)

if __name__=='__main__':export(*sys.argv[1:])

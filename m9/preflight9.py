"""Gather development evidence. A packaging step, never imported by trials."""
import numpy as np
from pathlib import Path
import shutil
from common9 import *
from progress9 import basic
from freeze9 import verify
from grip9 import assess

def run():
    hashed=verify()
    src=Z/'dev'
    dst=Z/'evidence/development'
    dst.mkdir(exist_ok=True,parents=True)
    shutil.copy2(Z/'freeze.json',dst.parent/'freeze.json')
    for rel in ['old/same_tick.csv','old/windows.csv','old/checks.csv','old/checks.json',
                'old/ab02_2130_live.png','old/ab02_2130_archive.png','positive/paired.json',
                'positive/hidden.json','gap9.log']:
        shutil.copy2(src/rel,dst/Path(rel).name)
    for g in 'CD':
        for f in ['adjacent.npz','receipt.json','timing.json','observer.json','live_2135.png','live_2140.png']:
            shutil.copy2(src/'positive'/g/f,dst/(g+'_'+f))
    diag=[]
    for p in sorted((src/'probes').glob('*/check.json')):
        r=read(p)
        shutil.copy2(p,dst/(p.parent.name+'.json'))
        runs={x['ticks']:x for x in r['samples'] if x['run']=='measured' and not x['error']}
        for n in (1,5,25):
            x=runs.get(n,{})
            a=r['input']
            diag.append(dict(case=r['name'],mode=r['mode'],tick=r['tick'],physics_steps=n,
                control_steps=n/5,first_error=r['errors'][0]['error'] if r['errors'] else 0,
                completed=int(n in runs),pin_mm=r['pin_mismatch_mm'],min_mm=a['min_mm'],
                link1866_mm=a['edge1866_1867_mm'],min_support_mm=a['min_gap_mm'],
                self_crossings=r['self_crossings'],penetrating=a['penetrating_tri_part_pairs'],
                correction_mm=r.get('conditioning',{}).get('mean_mm'),
                mean_drift_mm=x.get('mean_mm'),max_drift_mm=x.get('max_mm'),p95_drift_mm=x.get('p95_mm'),
                wall_ms=x.get('elapsed_ms'),rejected_ms=r['errors'][0]['elapsed_ms'] if r['errors'] else None))
    table(dst/'stationary.csv',diag)
    records=[];grips=[]
    for f in sorted((src/'first').glob('*/*/*/complete.json')):
        p=f.parent
        row=basic(p)
        records.append(row)
        for gr in assess(p):
            grips.append(dict(**{k:row[k] for k in ('test','key','group')},**gr))
    table(dst/'old_episodes.csv',records)
    table(dst/'old_grips.csv',grips)
    assert len(records)==11
    print('Packaged',hashed,len(records),len(grips))
if __name__=='__main__':run()

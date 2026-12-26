"""Draw splits before any teacher, student, or formal evaluation. No rejection sampling."""
from common7 import HERE,BASE,PARENT,dump,read,digest
import argparse
import numpy as np


def build():
    rng = np.random.default_rng(2026122607)
    rows = []
    def add(key,group,pose,source='stratified'):
        x,y,a = pose
        rows.append(dict(id=key,split=group,x_mm=float(x),y_mm=float(y),yaw_deg=float(a),
                         seed=int(rng.integers(1,2**31)),source=source))
    # These are training-only replicates of three known M6 starts.
    for i,y in enumerate([0,-10,-20]):
        add(f'tr{i:02d}','train',[0,y,0],'M6 train only')
    for label,group,start,n in [('tr','train',3,21),('va','validation',0,4),
                                ('ab','comparison',0,6),('m9_','reserve_M9',0,20),
                                ('extra','train_reserve',0,24)]:
        # Latin hypercube. Yaw defined about the blanket centre BEFORE dropping.
        u = np.array([(rng.permutation(n)+rng.random(n))/n for _ in range(3)]).T
        for i,v in enumerate(u):
            v = np.round((2*v-1)*[12.,13.,.65],4)
            assert v[1]!=0 and v[2]!=0
            add(label+f'{i+start:02d}',group,v)
    assert len({r['seed'] for r in rows})==len(rows)==len(set((r['x_mm'],r['y_mm'],r['yaw_deg']) for r in rows))
    return dict(parent=PARENT,latin_hypercube_seed=2026122607,limits=[12.,13.,.65],
                canonical_seed=read(BASE/'m4/config.json')['seed'],scenes=rows,
                supplement='If fewer than 12 usable full cover demonstrations, add training reserve in order in blocks of 8, at most 24.',
                note='Explicit rigid transforms fully define the deterministic drop. No other randomized geometry. Per-case seeds set independent noise streams.')


if __name__=='__main__':
    if not (HERE/'split.json').exists():
        dump(HERE/'split.json',build())
    assert read(HERE/'split.json')==build()
    print('Split verified',len(build()['scenes']))

"""Deterministic supplement. Preserve M7's distribution and 20-row stratum design."""
from pathlib import Path
import json,hashlib
import numpy as np

BASE=Path(__file__).resolve().parent.parent
BLOCK=20
BATCH=4
SEED=20261228092
MODES=('stock','fit')
DEVS=('tr00',)+tuple(f'ab{i:02d}' for i in range(6))

def old():
    return json.loads((BASE/'m7/split.json').read_bytes())

def position(a):return (a['x_mm'],a['y_mm'],a['yaw_deg'])

def draw(nblocks):
    assert nblocks>=0
    split=old()
    assert split['limits']==[12.,13.,.65]
    previous=split['scenes']
    seen={position(r) for r in previous}
    seeds={r['seed'] for r in previous}
    assert len(seen)==len(seeds)==len(previous)
    rng=np.random.default_rng(SEED)
    result=[]
    for b in range(nblocks):
        # Same three independently permuted jittered axes and rounding as split7.
        u=np.array([(rng.permutation(BLOCK)+rng.random(BLOCK))/BLOCK for _ in range(3)]).T
        for j,v in enumerate(u):
            x,y,yaw=np.round((2*v-1)*split['limits'],4)
            index=b*BLOCK+j
            record=dict(id=f's92_{index:04d}',split='supplement_M92',x_mm=float(x),
                     y_mm=float(y),yaw_deg=float(yaw),seed=int(rng.integers(1,2**31)),source='stratified')
            # Stop on a collision, never redraw conditioned on outcome.
            assert y!=0 and yaw!=0 and position(record) not in seen and record['seed'] not in seeds
            seen.add(position(record));seeds.add(record['seed'])
            result.append(record)
    assert len({r['id'] for r in previous+result})==len(seen)==len(seeds)
    return result

def batches(n):
    return draw((n*BATCH+BLOCK-1)//BLOCK)[:n*BATCH]

def dev():
    src={r['id']:r for r in old()['scenes']}
    assert all(src[k]['split'] in ('train','comparison') for k in DEVS)
    return [src[k] for k in DEVS]

def blockhash(rows):
    return hashlib.sha256(json.dumps(rows,separators=(',',':'),sort_keys=True).encode()).hexdigest()

def matching(flags):
    return ('both_fail','gain','loss','both_pass')[2*int(bool(flags[0]))+int(bool(flags[1]))]

if __name__=='__main__':
    # Only exercise the generator. No simulation or write.
    a=draw(30)
    assert draw(1)==a[:20] and batches(6)==a[:24]
    print(len(old()['scenes']),len(a),'disjoint placements and seeds',blockhash(a[:20]))

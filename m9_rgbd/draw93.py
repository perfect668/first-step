"""Draw one fixed, paired block, before any new placement simulation."""
import os,sys
from pathlib import Path
import numpy as np
from common9 import Z,M,read,sha,table
from queue9 import atomic,lock
from stream9 import BLOCK,position,draw
D=Path(__file__).resolve().parent
H9=Path(os.environ['H9'])

def previous():
    split=read(M/'split.json')
    assert BLOCK==20 and split['limits']==[12.,13.,.65]
    old=split['scenes']
    blocks=sorted((H9/'revision/blocks').glob('block_*.json'))
    assert len(blocks)>=6
    prior=[r for b in blocks for r in read(b)['rows']]
    assert prior==draw(len(blocks))
    return old+prior,dict(m7=len(old),m7_hash=sha(M/'split.json'),m92=len(prior),
        blocks={p.name:sha(p) for p in blocks},limits=split['limits'])

def generate():
    seed=read(D/'config.json')['seed']
    prior,source=previous()
    rng=np.random.default_rng(seed)
    u=np.array([(rng.permutation(BLOCK)+rng.random(BLOCK))/BLOCK for _ in range(3)]).T
    assert all(np.array_equal(np.sort((col*BLOCK).astype(int)),np.arange(BLOCK)) for col in u.T)
    block=[]
    for j,v in enumerate(u):
        x,y,yaw=np.round((2*v-1)*source['limits'],4)
        r=dict(id=f'rgbd_{j:02d}',split='paired_M93_RGBD',x_mm=float(x),y_mm=float(y),yaw_deg=float(yaw),
               seed=int(rng.integers(1,2**31)),source='stratified')
        assert y!=0 and yaw!=0
        block.append(r)
    return dict(seed=seed,groups=['G0','G1','G2','G3'],n=BLOCK,comparators=source,rows=block),prior

def main(reproduction):
    assert not (Z/'formal').exists()
    data,prior=generate()
    others=[]
    for path in sorted(Z.parent.iterdir()):
        if path.resolve()==Z or not path.is_dir():continue
        if not path.name.lower().startswith(('m93','m9.3','m9_rgbd','m9_3')):continue
        f=path/'placements.json'
        assert f.is_file(),f'Inspect earlier placement list in {path}'
        old=read(f)
        others.append(path.name)
        if reproduction and old==data:continue
        prior.extend(old['rows'])
    if reproduction:
        assert read(D/'evidence/placements.json')==data
    poses=set(map(position,prior))
    seeds={r['seed'] for r in prior}
    ids={r['id'] for r in prior}
    for r in data['rows']:
        assert position(r) not in poses and r['seed'] not in seeds and r['id'] not in ids
        poses.add(position(r));seeds.add(r['seed']);ids.add(r['id'])
    with lock(Z/'placements.lock'):
        path=Z/'placements.json'
        if path.exists():assert read(path)==data
        else:
            atomic(path,data)
            table(Z/'placements.csv',data['rows'])
            atomic(Z/'dedup.json',dict(previous=len(prior),other_m93=others,new=len(data['rows']),
                duplicate_poses=0,duplicate_seeds=0,manifest=sha(path),reproduction=reproduction))
    print('PRECOMMITTED',len(data['rows']),sha(path),'prior',len(prior),'other',others)
if __name__=='__main__':main('--reproduce' in sys.argv)

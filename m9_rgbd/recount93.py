"""Recompute offline errors from the lossless decoded predictions in scratch.

Inputs, calibrated predictions and archived reductions are opened read-only.
Reconstruct all 152 reductions and all statistical tables. This is not a new
inference run. Validation includes all states, not just the published medians.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from common9 import Z,R,read,load,rows,sha,table,dump
from offline93 import key,output
import reduce93
import offline_tables93 as tables

def score(job):
    r,work=job
    pool=r['pool']
    src=output(r)
    old=Z/'reduced'/pool/key(r)
    proof=read(src/'complete.json')
    n=r['n']
    assert proof['frames']==n and proof['signature']==read(Z/'freeze.json')['offline']
    assert proof['verified_masks']==sorted(set((0,n//2,n-1)))
    assert proof['modes']==['V0','VT','VH','VB']
    total=0
    for block in proof['blocks']:
        assert block['start']==total
        total+=block['n']
    assert total==n
    assert proof['archive']==sha(src/'meshes.zst') and proof['info']==sha(src/'diagnostic.npz')
    assert proof['prior']==sha(Z/'prior'/pool/(key(r)+'.npy'))
    # Patch the destination in the scoring module only. offline93 and all
    # other dependencies continue to read from their original roots.
    with patch.object(reduce93,'Z',work):
        idx,frames,elapsed=reduce93.one(r)
        assert idx==r['idx'] and frames==n and elapsed!='cached'
    new=work/'reduced'/pool/key(r)
    original=read(old/'complete.json')
    repeated=read(new/'complete.json')
    for k in original:
        if k not in ('seconds','errors'):assert original[k]==repeated[k],(old,k)
    for path,rec in ((old,original),(new,repeated)):
        assert sha(path/'coverage.csv')==rec['coverage']
        assert sha(path/'errors.npz')==rec['errors']
    a,b=load(old/'errors.npz'),load(new/'errors.npz')
    assert set(a)==set(b)
    for k in a:
        assert a[k].dtype==b[k].dtype and a[k].shape==b[k].shape
        np.testing.assert_array_equal(a[k],b[k],err_msg=f'{old} {k}')
    return dict(idx=idx,pool=pool,scene=r['scene'],episode=r['episode'],frames=n,unique=int(a['unique'].sum()),
         archive=sha(src/'complete.json'),reduction=sha(old/'complete.json'),blocks=len(proof['blocks']),
         mask_parity_frames=len(proof['verified_masks']),all_errors_match=1,coverage_match=1,fields=len(a))

def recount(jobs,write=False):
    episodes=read(R/'episodes.json')
    assert len(episodes)==152
    s=Z/'summary'
    orig=s/'offline'
    index=read(orig/'aggregate.json')
    assert not index['preview']
    with TemporaryDirectory(dir=Z/'tmp',prefix='recount93_') as tmp:
        dest=Path(tmp)
        for f in ('inventory.csv','inventory.json','freeze.json'):
            (dest/f).symlink_to(Z/f)
        rec=[]
        with ProcessPoolExecutor(jobs) as pool:
            for r in pool.map(score,[(x,dest) for x in episodes]):
                rec.append(r)
                if len(rec)%8==0:print('Rechecked',len(rec),'of 152',flush=True)
        assert sum(x['frames'] for x in rec)==92042 and sum(x['unique'] for x in rec)==78635
        with patch.object(tables,'Z',dest):
            folder=tables.run()
        assert folder.is_relative_to(dest)
        fresh=read(folder/'aggregate.json')
        assert fresh.keys()==index.keys() and fresh['source']==index['source']
        assert fresh['tables'].keys()==index['tables'].keys()
        hashes={}
        for k,item in index['tables'].items():
            p=k+'.csv'
            assert item['sha']==sha(orig/p)
            if k=='manifest':
                # Time to recompute each episode changes the receipt digest.
                for a,b,r in zip(rows(orig/p),rows(folder/p),rec,strict=True):
                    assert a['reduction']==r['reduction'] and a['archive']==r['archive']
                    assert a['idx']==b['idx']==str(r['idx'])
                    assert a.keys()==b.keys()
                    for name in a:
                        if name!='reduction':assert a[name]==b[name]
            else:assert item==fresh['tables'][k] and item['sha']==sha(folder/p),p
            hashes[p]=item['sha']
        proof=dict(source=sha(__file__),reduce=sha(reduce93.__file__),tables=hashes,
             episodes=len(rec),ticks=sum(x['frames'] for x in rec),blocks=sum(x['blocks'] for x in rec),
             mask_check_frames=sum(x['mask_parity_frames'] for x in rec))
        if write:
            table(s/'recount.csv',rec)
            proof['details']=sha(s/'recount.csv')
            dump(s/'recount.json',proof)
        else:
            proof['details']=sha(s/'recount.csv')
            assert proof==read(s/'recount.json')
            assert [{k:str(v) for k,v in x.items()} for x in rec]==rows(s/'recount.csv')
        print('Exact offline reproduction',len(rec),'sequences',proof['ticks'],'states',len(hashes),'tables')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('-j',type=int,default=4)
    p.add_argument('--write',action='store_true',help='Store post-hoc evidence in summary/, otherwise read only')
    a=p.parse_args()
    recount(a.j,a.write)

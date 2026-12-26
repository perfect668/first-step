"""Check the separate initial comparison without the EnJade runtime."""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

HERE = Path(__file__).resolve().parent
INDEX = HERE/'initial'
SUMMARY = ['lock.json','runs.json','results.csv','pairs.csv','timing.csv','reorder.csv','differences.csv']
PARTS = ('other_calf','right_thigh','left_thigh','trunk')


def file_hash(path):
    h = sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):
            h.update(b)
    return h.hexdigest()


def verify(path,raw=None):
    assert __debug__
    assert file_hash(path)==(INDEX/'archive.sha256').read_text().split()[0]
    with ZipFile(path) as z:
        def read(key):
            return json.loads(z.read(key))
        def rows(key):
            return list(csv.DictReader(io.StringIO(z.read(key).decode())))
        def arrays(key):
            with np.load(io.BytesIO(z.read(key)),allow_pickle=False) as v:
                return {k:v[k] for k in v}
        assert z.testzip() is None
        manifest = read('sha256.json')
        assert sorted(z.namelist())==sorted([*manifest,'sha256.json'])
        for key,h in manifest.items():
            assert sha256(z.read(key)).hexdigest()==h,key
        for key in SUMMARY:
            assert (INDEX/key).read_bytes()==z.read(key)
        lock = read('lock.json')
        assert lock['params']==json.loads((HERE/'m6.json').read_text())
        for key,h in lock['hashes'].items():
            assert sha256(z.read('online/'+key)).hexdigest()==h
        if raw:
            for key,h in read('raw_sha256.json').items():
                assert file_hash(raw/key)==h,key
        results = rows('results.csv')
        runs = read('runs.json')
        assert len(results)==len(runs)==10
        eq,near=np.testing.assert_array_equal,np.testing.assert_allclose
        decisions,bad=0,{}
        for r,t in zip(results,runs):
            name,mode = r['case'],r['group']
            assert (name,mode)==(t['case'],t['mode']) and t['returncode']==0
            assert read(name+'/pair.json')['same']
            p = name+'/'+mode+'/'
            assert read(p+'result.json')==t['result']
            assert read(p+'condition.json')['params']==lock['params']
            assert r['status']==('pass' if t['result']['passed'] else
                                 'startup_timeout' if not read(p+'states.json')['S0']['stable'] else 'failure')
            masks = arrays(p+'masks.npz')
            for j,s in enumerate(masks['names']):
                assert s in ('S0','S1','S2')
                count = masks['right_calf_covered'][j].sum()
                near(float(r[s]),count/9400,rtol=0,atol=1e-15)
                for part in PARTS:
                    if j:
                        a = masks[part+'_covered']
                        near(float(r[s+'_'+part]),np.sum(a[0]&~a[j])/np.sum(a[0]),rtol=0,atol=1e-15)
            if mode=='A' or not int(r['decisions']):
                continue
            d,x = arrays(p+'decisions.npz'),arrays(p+'reorder.npz')
            n,k = d['weight'].shape
            decisions += n
            assert k==8 and n==int(r['decisions'])==len(rows(p+'commands.csv'))
            assert len(rows(p+'candidates.csv'))==n*(k+2)
            cost = np.sum(d['terms'][:,:k],axis=(2,3))
            ok = d['error'][:,:k]==0
            cost[~ok] = np.inf
            assert ok.any(1).all()
            near(cost[ok],d['cost'][:,:k][ok],rtol=1.e-12,atol=1.e-12)
            u = np.exp(-(cost-cost.min(axis=1,keepdims=True))/lock['params']['temperature'])
            w = u/u.sum(axis=1,keepdims=True)
            near(w,d['weight'],atol=1.e-12,rtol=1.e-12)
            near(np.einsum('nk,nkht->nht',w,d['applied'][:,:k]),d['weighted'],atol=1.e-12,rtol=1.e-12)
            eq(x['valid'],ok)
            eq(x['tick'],d['tick'])
            same = x['source']==x['reordered']
            eq(x['weight'][same],d['weight'][same])
            for i,j in np.argwhere(x['max_mm'].max(2)>0):
                assert not same[i]
                bad[name,i,j]=x['delta_mm'][i]
        items = rows('differences.csv')
        assert decisions==845 and len(bad)==len(items)==7
        for r in items:
            near(float(r['first_step_mm']),bad[r['case'],int(r['round']),int(r['candidate'])])
        print('Initial comparison verified:',len(results),'attempts,',decisions,'decisions,',
              len(bad),'reorder discrepancies. Peak change',round(max(bad.values()),6),'mm.')


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('archive',type=Path,nargs='?',default=HERE.parent/'M6_initial.zip')
    ap.add_argument('--raw',type=Path)
    args=ap.parse_args()
    verify(args.archive,args.raw)

"""Build raw motion statistics before seeing any fresh test outcomes."""
from pathlib import Path
import argparse,os,time
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import numpy as np
from common9 import Z,read,dump,sha,table
from clipdata93 import Clip,catalog
from motion93 import Motion,classify
import motion93
from queue9 import lock
D=Path(__file__).resolve().parent

def one(item):
    split,r=item
    c=Clip(split,r)
    sig=sha(motion93.__file__)
    folder=Z/'clips'/split/('motion_'+sig[:10])
    folder.mkdir(exist_ok=True)
    p=folder/(r['key']+'.json')
    with lock(p.with_suffix('.lock')):
        if p.exists():
            m=read(p)
            assert m['source']==sig and m['hash']==r['hash']
            return m
        probe=Motion(c.sample(2),c.p['tip'][2])
        for i in range(3,len(c.t)):
            probe.observe(c.sample(i),c.p['tip'][i])
            del c.cache[i]
        m=dict(scene=r['scene'],key=r['key'],grasp=r['grasp'],actual=int(bool(r['actual'])),source=sig,
               hash=r['hash'],base=probe.counts,series=probe.rows)
        dump(p,m)
        return m

def score(data,rules):
    rows=[]
    for q in data:
        s=classify(q['series'][:rules['commands']],rules)
        row={k:q[k] for k in ('scene','key','grasp','actual')}
        row.update(motion=s['motion'])
        for v,d in s['views'].items():
            row.update({v+'_'+k:x for k,x in d.items()})
        rows.append(row)
    return rows
def main():
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['train','validation','history'])
    p.add_argument('--ready',action='store_true')
    p.add_argument('-j',type=int,default=3)
    args=p.parse_args()
    pool=args.split
    rr=catalog(pool)
    jobs=[(pool,r)for r in rr if (Z/'clips'/pool/'raw'/r['key']/'index.json').is_file()]
    if not args.ready:assert len(jobs)==len(rr)
    with ProcessPoolExecutor(args.j) as workers:data=list(workers.map(one,jobs))
    rules=read(D/'config.json')['probe']
    rows=score(data,rules)
    table(Z/'clips'/pool/'motion.csv',rows)
    for g in [1,2]:
        for actual in [0,1]:
            print(pool,g,actual,Counter(z['motion'] for z in rows if z['grasp']==g and z['actual']==actual))
            for key in ('top','head'):
                sub=[z for z in rows if z['grasp']==g and z['actual']==actual and key+'_dz'in z]
                if not sub:continue
                print(key,'n',len(sub),'ranges p10 median p90', *[np.quantile([x[key+'_'+k] for x in sub],[.1,.5,.9]).round(2) for k in ['dz','slope','corr','ratio']])
if __name__=='__main__':main()

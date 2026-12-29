"""Post-seal sensitivity of *fixed* VB on the SAME validation tracking frames.
No supplementation, actions, motion program, parameter selection or tuning.
Only a packet copy is altered. All validities remain consistent with the codes.
"""
from pathlib import Path
import time
import numpy as np
from common9 import Z,rows,read,load,table,dump,sha,digest,nominal
from clipdata93 import catalog,Clip
from rig93 import TD,HD,HR
from bench93 import selected,edge_pair,edge_metrics
from fuse93 import fuse,SETTINGS
from condition9 import condition
from cloth import Grip
from functools import lru_cache

CASES=('nominal','drop_tiles_25pct','head_Zext_minus2','head_Zext_plus2','optical_minus2','optical_plus2')
@lru_cache(4)
def tiles(shape):
    y,x=np.ogrid[:shape[0],:shape[1]]
    return ((y//8+3*(x//8))%4)==0

def variant(packet,case):
    views={k:dict(x) for k,x in packet['views'].items()}
    edited=dict(packet,views=views)
    if case.startswith('head_Zext'):
        # Same rigid translation of both head cameras in the bed frame.
        error=.002 if case.endswith('plus2') else -.002
        for k in (HD,HR):
            T=views[k]['T'].copy()
            T[2,3]+=error
            views[k]['T']=T
    if case.startswith('optical_') or case.startswith('drop_tiles'):
        for k in (TD,HD):
            v=views[k]
            raw=v['raw'].copy()
            if case.startswith('optical_'):
                valid=raw!=0
                raw[valid]=np.clip(raw[valid].astype(int)+(2 if case.endswith('plus2') else -2),1,65535)
            else:raw[tiles(raw.shape)]=0
            v.update(raw=raw,valid=raw!=0)
    assert edited['tick']==packet['tick']
    return edited

def main():
    assert read(Z/'freeze.json')['settings']==SETTINGS
    dest=Z/'summary/clips'
    ref={x['key']:x for x in rows(dest/'geometry.csv') if x['pool']=='validation' and x['mode']=='VB'
        and x['version']=='used' and x['step']=='track'}
    assert len(ref)==37
    m=nominal()[1]
    result=[];summary=[]
    start=time.monotonic()
    for r in catalog('validation'):
        c=Clip('validation',r)
        target=load(c.path/'targets.npz')['q'][1]
        q0=c.prior()[1]
        p=c.sample(1)
        k,_=selected(r)
        ids=edge_pair(k,r['grasp'])
        T=c.p['tip'][2]
        before=digest(*[x[item] for x in p['views'].values() for item in ('raw','K','T')])
        for name in CASES:
            edit=variant(p,name)
            q,d,meta=fuse(q0,edit,'VB')
            estimate,_=condition(q,Grip.empty(c.p['tip'][1],c.p['gap'][1]),m)
            err=edge_metrics(estimate,target,ids,T)
            if name=='nominal':
                for col,v in err.items():assert abs(float(ref[r['key']][col])-v)<1.e-7
            result.append(dict(pool='validation',key=r['key'],scene=r['scene'],grasp=r['grasp'],case=name,
                tick=p['tick'],closure=r['tick'],mode='VB',version='used',fallback=int(meta['fallback']),
                missing_top=1-edit['views'][TD]['valid'].mean(),missing_head=1-edit['views'][HD]['valid'].mean(),**err))
        assert before==digest(*[x[item] for x in p['views'].values() for item in ('raw','K','T')])
    for g in (1,2):
        for name in CASES:
            sub=[r for r in result if r['grasp']==g and r['case']==name]
            assert len(sub)==(4 if g==1 else 33)
            s=dict(grasp=g,case=name,n=len(sub),scenes=len({r['scene'] for r in sub}),
                fallback=sum(x['fallback'] for x in sub))
            for measure in ('midpoint','height','normal','approach','height_abs','normal_abs','approach_abs','angle',
                            'missing_top','missing_head'):
                x=np.array([r[measure] for r in sub])
                s[measure+'_median'],s[measure+'_p95']=np.quantile(x,[.50,.95])
            summary.append(s)
    table(dest/'sensitivity_detail.csv',result)
    table(dest/'sensitivity.csv',summary)
    print('Validation-only check',len(ref),'unchanged nominal frames',len(CASES),'settings',time.monotonic()-start)
if __name__=='__main__':main()

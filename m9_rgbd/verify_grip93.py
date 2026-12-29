"""Associate material IDs only after the raw motion check. No true binding.
No changes to M5 capture. All trial meshes and views are explicitly unpinned.
"""
import numpy as np
from motion93 import Motion,classify
from fuse93 import SETTINGS
from cloth import Grip
from motion import CLOSED
from pinch import capture
from common9 import digest

def propose(estimate,tip,mesh):
    g=Grip.empty(tip,CLOSED)
    result=capture(g,estimate,mesh)
    return g,result

def hypothesis(t,q,diag,T,mesh):
    grip,report=propose(q,T,mesh)
    return dict(tick=int(t),q=q,T=T,diag=diag,ids=grip.ids.tolist(),method=report['method'],
                local=grip.local.copy())

def resolve(old,raw,obs,chosen,rules):
    """All candidates must themselves pass capture in an unbound image.
    Closure-local geometry is compared in the contemporaneous tool frame.
    A recovered segment needs post-lift support from independent visible data.
    """
    meta=dict(original=old.ids.tolist(),motion=raw['motion'],motion_details=raw['views'],
        id_ok=False,offset_ok=False,offset_error_mm=None,proposals=[],ids=[],local_m=[],method='none')
    def stop(label,reason):
        return dict(meta,label=label,reason=reason)
    if raw['motion']=='empty':return stop('empty','no_coherent_motion')
    if raw['motion']!='held':return stop('reject','insufficient_motion')
    options={}
    for e in obs:
        meta['proposals'].append(dict(tick=e['tick'],ids=e['ids'],method=e['method'],mesh=digest(e['q'])))
        if e['ids']:options.setdefault(tuple(e['ids']),[]).append(e)
    if not options:return stop('reject','no_legal_material')
    if len(options)>1:return stop('reject','conflicting_material')
    ids,candidates=next(iter(options.items()))
    if not len(old.ids):
        if len(ids)!=2:return stop('reject','no_segment_for_recovery')
        if tuple(chosen)!=ids:return stop('reject','untracked_segment')
    if len(old.ids) and tuple(old.ids)!=ids:return stop('reject','original_disagreement')
    # Legal choices are not moved/averaged to manufacture a grasp. Use the
    # closure estimate when present. For recovery select the legal medoid.
    samples=[]
    for i,a in enumerate(obs):
        xy=(a['q'][list(ids)].astype('d')-a['T'][:3,3])@a['T'][:3,:3]
        visible=bool((a['diag'][list(ids),:4]>.07).any())
        samples.append((xy,visible,i>=2))
    def residual(local):
        return np.array([np.linalg.norm(x-local,axis=1).max()*1000 for x,v,after in samples])
    if len(old.ids):
        anchor=old.local
        source=obs[1]['tick']
    else:
        winner=min(candidates,key=lambda a:np.median(residual(a['local'])))
        anchor=winner['local']
        source=winner['tick']
    diff=residual(anchor)
    good=np.array([v and after for _,v,after in samples]) & (diff<=rules['local_mm'])
    support=int(good.sum())
    meta.update(proposed_ids=list(ids),source=source,lift_support=support,
                offset_error_mm=float(np.median(diff[2:])),residual_mm=diff.tolist())
    if support<rules['support']:return stop('reject','unconfirmed_offset')
    meta.update(id_ok=True,offset_ok=True,ids=list(ids),local_m=anchor.tolist(),
                method='linear_edge' if len(ids)==2 else 'vertex')
    return stop('held','retained' if len(old.ids) else 'recovered')

class Trial:
    """No use of grip.target. The controller clears its estimated grip temporarily."""
    def __init__(self,pre,close,old,chosen,mesh,rules=None):
        self.rules=SETTINGS['probe'] if rules is None else rules
        self.close_tick=close['tick']
        self.old=old.clone()
        self.mesh=mesh
        self.chosen=chosen
        self.evidence=[]
        tip=close['tip']
        self.motion=Motion(close['packet'],tip)
        for x in (pre,close):
            assert not x['locked']
            self.evidence.append(hypothesis(x['tick'],x['used'],x['diag'],tip,mesh))
        assert pre['tick']<close['tick']
        assert self.evidence[-1]['ids']==self.old.ids.tolist()
    def add(self,frame):
        assert not frame['locked']
        self.motion.observe(frame['packet'],frame['tip'])
        if len(self.motion.rows) in self.rules['anchor_steps']:
            self.evidence.append(hypothesis(frame['tick'],frame['used'],frame['diag'],frame['tip'],self.mesh))
    def decision(self):
        assert len(self.motion.rows)==self.rules['commands']
        proof=classify(self.motion.rows,self.rules)
        result=resolve(self.old,proof,self.evidence,self.chosen,self.rules)
        result.update(start=self.close_tick,steps=self.rules['commands'],
             end=self.motion.prev,series=self.motion.rows,base=self.motion.counts)
        return result

def accept(tip,result):
    g=Grip.empty(tip,CLOSED)
    if result['label']=='held':
        g.ids=np.array(result['ids'],'i4')
        g.local=np.array(result['local_m'],'d')
        assert len(g.ids) in (1,2) and g.local.shape==(len(g.ids),3)
    else:assert not result['ids']
    return g

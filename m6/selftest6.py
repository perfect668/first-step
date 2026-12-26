"""Post-run fault injection for the policy's fallback paths. No EnJade trial is counted here."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
from lock6 import keep,read
from planner6 import Planner
from cost6 import combine


class Recorded:
    def __init__(self,d,cost,failures):
        self.cost = cost
        self.d = d
        self.failures = list(failures)
        self.inputs = []
        self.k = None  # The original first move has an exact unmodified joint solution.

    def evaluate(self,obs,path,idx,noise,groups,clock,substeps=False):
        if not substeps:
            return dict(cost=self.cost,applied=self.d['applied'][0,:-1])
        self.inputs.append(noise.copy())
        code = self.failures.pop(0)
        return dict(ok=np.ones((1,5),bool),failed_at=np.array([int(code!=0)]),error=np.array([code]),
                    j=self.d['j'][0,-2][None])


def test(src,dest):
    cfg = read(src/'planner.json')['params']
    d = np.load(src/'decisions.npz')
    k = cfg['K']
    c = d['cost'][0,:-1]
    assert np.isfinite(c).all() and np.ptp(c[:k])>cfg['tie']
    prev = SimpleNamespace(j=d['start_j'][0])
    next_cmd = SimpleNamespace(j=d['prior_j'][0])
    path = SimpleNamespace(steps=[SimpleNamespace(previous=prev,current=next_cmd)])
    planner = object.__new__(Planner)
    planner.cfg = cfg
    planner.k = k
    clock = SimpleNamespace(add=lambda name:None)
    cases = [('no_valid',np.full(k+1,np.nan),[0],'no_valid'),
             ('one_valid',np.r_[c[0],np.full(k,np.nan)],[0],'no_contrast'),
             ('equal_cost',np.ones(k+1),[0],'no_contrast'),
             ('mixed_collision',c,[5,0],'mix_collision'),
             ('mixed_speed',c,[2,0],'mix_speed'),
             ('rule_also_invalid',c,[5,1],'mix_collision')]
    results = []
    for label,score,failures,expected in cases:
        planner.model = model = Recorded(d,score,failures)
        rec,w,mix,why,trial,chosen,cmd = planner.plan(None,prev,path,0,d['noise'][0,:-1],clock)
        assert not model.failures and why==expected
        assert all(w[~np.isfinite(score[:k])]==0)
        assert not model.inputs[-1].any()
        if len(failures)>1:
            assert model.inputs[0].any()
        assert (cmd is None)==bool(failures[-1])
        if cmd is not None:
            assert cmd is next_cmd
        results.append(dict(test=label,reason=why,rechecks=len(model.inputs),stopped=cmd is None))
    weights,mix,why = combine(np.array([1.e5,-1.e5,np.nan]),np.zeros((3,5,3)),cfg)
    np.testing.assert_array_equal(weights,[0.,1.,0.])
    assert not why and not mix.any()
    keep(dest,dict(kind='posthoc_software_fault_injection',source='standard/B, round 0',
                   checks=results,extreme_cost_normalization=True))
    print('Control-flow tests passed',len(results),'plus numerical normalization',flush=True)


if __name__=='__main__':
    root = Path(sys.argv[1])
    test(root/'standard/B',root/'fallback_tests.json')

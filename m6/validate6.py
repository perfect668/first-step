"""Full zero-correction roll with intermittent online batch permutation and isolation tests."""
import json
from pathlib import Path
import sys
import numpy as np
from planner6 import Planner,evidence,groups,Clock,Snapshot,now
from cost6 import combine
from paths import advance
from run6 import run
from assess import save


class Validation(Planner):
    def decide(self,s,path,idx,build):
        phase = path.steps[idx].phase
        obs = Snapshot.live(s,phase)
        if (idx==0 or idx==len(path.steps)-1 or phase!=path.steps[idx-1].phase or
                (phase=='place' and idx==len(path.steps)-5) or obs.tick in (2230,2240,2320,2370,2605,2610,2620)):
            print('validation',obs.tick,phase,flush=True)
            before = evidence(s)
            if not self.model.warmed:
                self.warm_ms = self.model.warm(obs)
            noise = self.draw()
            order = np.arange(self.k).reshape(2,-1).T[::-1].ravel()
            order = np.roll(order,1)
            results = []
            for perm in (None,order):
                t = Clock()
                rec,w,mix,reason = self.propose(obs,path,idx,noise,t,perm)
                times = t.finish(obs,0)
                out = dict(**rec,weight=w,mixed=mix)
                suffix = 'base' if perm is None else 'permuted'
                np.savez(s.out/(str(obs.tick)+'_'+suffix+'.npz'),**out)
                results.append((out,reason,times))
            (a,why,ta),(b,why2,tb) = results
            for key in a:
                np.testing.assert_array_equal(a[key],b[key],err_msg=key)
            assert why==why2
            silent = self.model.evaluate(obs,path,idx,np.zeros_like(noise),groups(self.cfg),Clock())
            assert np.all(silent['error']==0),silent['error']
            for row in silent['q']:
                np.testing.assert_array_equal(row,silent['q'][-1])
            _,delta,reason = combine(silent['cost'][:-1],silent['applied'][:-1],self.cfg)
            assert reason=='no_contrast' and not delta.any()
            after = evidence(s)
            assert before==after
            self.audits.append(dict(tick=obs.tick,phase=phase,before=before,after=after,
                  order=order,weight=a['weight'],errors=a['error'],cost=[float(x) if np.isfinite(x) else None for x in a['cost']],
                  nominal_unbind=a['unbind'][-1],zero_noise_reason=reason,
                  timing=[ta,tb],matched=list(a.keys())))
            save(s.out/'tests.json',self.audits)
            print('pass',obs.tick,phase,a['error'],a['weight'].round(3),
                  'ms',round(ta['total_ms'],1),a['unbind'][-1],flush=True)
        t = Clock()
        cmd = advance(self.model.k,s.last,path.steps[idx],np.zeros(3))
        t.add('kin')
        return cmd,t.finish(obs,build)


if __name__=='__main__':
    args = sys.argv
    params = json.loads(Path(args[2]).read_text())
    out = Path(args[1])
    run(out,0,'B',params,params['noise_seed'],Validation)
    other = Path(args[3])
    for f in ('events.json','raw.npz','states.json','settling0.npz'):
        assert (out/f).read_bytes()==(other/f).read_bytes(),f
    print('All live-state trials and the complete M5 zero perturbation trajectory match.')

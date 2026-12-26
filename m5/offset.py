"""Keep the final diagnostic frame when the unmodified M4 reset rejects S0."""
from pathlib import Path
import sys
import traceback
import numpy as np
from assess import save, target
from geometry import load_scene
from motion import Kinematics, OPEN
from simulation import reset, config, stability
from episode import Episode, BASELINE
from policy import full


def rejected(err,out,shift,expected=None):
    # M4 raises after populating Environment.history. Inspect the failed
    # reset frame for logging only. No additional advance and no manipulation.
    frames = [f for f,_ in traceback.walk_tb(err.__traceback__) if f.f_code is reset.__code__]
    if not frames or err.args[0][0]!='S0 failed to settle':
        raise err
    e = frames[-1].f_locals['env']
    q,v = e.history[0][-61:],e.history[1][-61:]
    assert not e.passed and e.tick==1440
    assert stability(q,v)==e.check==err.args[0][1]
    if expected is not None:
        assert expected==e.check
    c = e.cfg
    save(out/'config.json',c)
    k = Kinematics(c)
    T = k.at.tip
    ref = np.load(BASELINE)
    for name in ('near','far','head','foot','faces','pinned'):
        np.testing.assert_array_equal(e.mesh[name],ref[name])
    reg = target(c,load_scene(c)[1])
    np.savez(out/'settling0.npz',q=q,v=v)
    np.savez(out/'mesh.npz',**e.mesh)
    np.savez(out/'raw.npz',tick=[1440],j=k.park[None],gap=[OPEN],tip=T[None],goal=T[None],
             count=[0],pin_error=[0.],ids=np.full((1,2),-1,np.int32),held_xyz=np.full((1,2,3),np.nan),
             q=q[-1:],v=v[-1:],phase=['S0'])
    s0 = dict(tick=1440,window=e.check,stable=False,wait_ticks=1440,
              target=reg.result(q[-1],e.mesh['faces']))
    save(out/'states.json',{'S0':s0})
    save(out/'events.json',[dict(event='reset',tick=1440,shift_mm=shift,n=e.n,near_mid=q[-1,1271],
                               ref_mid=ref['q'][1271],passed=False),
                            dict(event='state',name='S0',**s0),
                            dict(event='stopped',tick=1440,reason='M4 S0 settling timeout')])
    print('Unstable S0, stopped before approach.',e.check,flush=True)


def run(out,shift):
    assert shift in (-20,20)
    try:
        s = Episode(out,shift)
    except RuntimeError as err:
        rejected(err,out,shift)
        return
    try:
        full(s)
    except ValueError as err:
        s.note('stopped',reason=str(err))
        print('development check stopped',err,flush=True)
    finally:
        s.dump()


if __name__=='__main__':
    run(Path(sys.argv[1]),int(sys.argv[2]))

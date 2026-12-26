"""One M7 live rollout in a fresh process. No snapshot insertion or resets at S1."""
import argparse
import numpy as np
import sys
from common7 import sha,read,dump,STAGES,REMOVE,RETURN,spec,root,HERE
from scene7 import Initial
from motion import Kinematics
from episode import Episode
from worlds import now
from record7 import finish
from paths import release_stream
import policy


class Trial(Initial):
    def __init__(self,out,record,group,model=None):
        arm = Kinematics
        if group!='A':
            from student7 import StudentArm
            arm = StudentArm
        super().__init__(out,record,arm)
        self.group,self.timing,self.brain = group,[],None
        if group!='A' and self.env.passed:
            from student7 import Student
            self.brain = Student(self,group,model,record)

    def original(self,phase,commands):
        it = iter(commands)
        while True:
            start = now()
            try:
                cmd = next(it)
            except StopIteration:
                break
            elapsed = (now()-start)*1000.
            self.timing.append(dict(phase=phase,tick=self.env.tick,total_ms=elapsed,
                 forward_ms=0.,reference_ms=0.,candidate_ms=0.,mix_ms=0.,
                 command_ms=elapsed,other_ms=0.,feedback_ms=0.))
            yield cmd

    def play(self,phase,commands,close=False,release=False,until=None):
        if phase in STAGES:
            assert not close and not release
            # Generator objects for original translations are not consumed by students.
            if self.group=='A':
                commands = self.original(phase,commands)
            else:
                commands = self.brain.stream(self,phase)
            if until is not None:
                original = until
                def until(state):
                    start = now()
                    reached = original(state)
                    elapsed = (now()-start)*1000.
                    self.timing[-1]['feedback_ms'] += elapsed
                    self.timing[-1]['total_ms'] += elapsed
                    return reached
        elif phase=='let_go' and self.group!='A':
            commands = release_stream(self.kin,self.last,True)
        super().play(phase,commands,close,release,until)

    def dump(self):
        super().dump()
        dump(self.out/'timing.json',self.timing)
        if self.brain is not None:
            self.brain.finish(self)


def run(out,key,group,model=None,keep_raw=False):
    record = spec(key)
    assert group in ('A','B','C','D','Z')
    assert (model is None)==(group=='A')
    assert group!='D' or record['split'] in ('train','train_reserve')
    if record['split']=='comparison':
        from freeze7 import authorize
        authorize(out,key,group,model)
    np.random.seed(record['seed'])
    s = Trial(out,record,group,model)
    dump(out/'condition.json',dict(scene=record,group=group,
         model_sha256=None if model is None else sha(model),source=sha(HERE/'run7.py')))
    try:
        if not s.env.passed:
            s.note('stopped',reason='M4 S0 settling timeout')
        else:
            policy.full(s)
    except ValueError as err:
        s.note('stopped',reason=str(err))
        print('stopped',key,str(err),flush=True)
    finally:
        s.dump()
    finish(out,record,group,keep_raw)


if __name__=='__main__':
    from pathlib import Path
    p = argparse.ArgumentParser()
    p.add_argument('key')
    p.add_argument('group',choices=list('ABCDZ'))
    p.add_argument('out',type=Path)
    p.add_argument('--model',type=Path)
    p.add_argument('--raw',action='store_true')
    a = p.parse_args()
    run(a.out,a.key,a.group,a.model,a.raw)

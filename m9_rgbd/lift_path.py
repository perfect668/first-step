"""Splice a decision at the two pre-lift exits only. Source pinned by base.json.
The original M5 generators own all poses, speeds and both lift trajectories.
"""
import inspect
import itertools
import numpy as np
import policy,regrasp
from types import SimpleNamespace
from motion import Kinematics
from unittest.mock import patch

def guarded(fn,extra):
    body=inspect.getsource(fn)
    check='if not len(s.grip.ids):'
    assert body.count(check)==1
    body=body.replace(check,'if not s.pending and not len(s.grip.ids):')
    if fn is policy.full:
        # Link this local copy to the copy of cover, never patch shared policy state.
        assert body.count('from regrasp import cover')==1
        body=body.replace('from regrasp import cover','')
    context=dict(fn.__globals__,**extra)
    exec(compile(body,'<lift_check:'+fn.__module__+'>','exec'),context)
    return context[fn.__name__]

def programs():
    cover=guarded(regrasp.cover,{})
    return guarded(policy.full,dict(cover=cover)),cover

def lift_commands(cfg,closed,grasp,n):
    """Diagnostic only, beginning at the exact jaw pose. Stop before transport.
    Extract the original M5 cubic sweep or the first M5 return waypoint. No binding.
    """
    k=Kinematics(cfg)
    k.at=closed
    k.mount(closed.j[:4])
    if grasp==1:
        class Got(Exception):pass
        def collect(knots):raise Got(knots)
        # Pass the pre-lift guard without constructing a synthetic grasp.
        s=SimpleNamespace(kin=SimpleNamespace(at=closed,curve=collect),pending=True)
        with patch.object(policy,'first_pick',lambda s:None):
            try:programs()[0](s)
            except Got as e:knots=e.args[0]
        stream=k.curve(knots)
        phase,commands=next(stream)
        assert phase=='lift_edge'
        return list(itertools.islice(commands,n))
    assert grasp==2
    text=inspect.getsource(regrasp.cover)
    part=text[text.index('    def go(phase,'):text.index("    go('spread'")]
    fns=dict(regrasp.__dict__)
    exec('def prefix(s):\n    k=s.kin\n'+part,fns)
    ans=[]
    def take(phase,commands,**opts):
        assert phase=='free_fold' and not opts.get('release')
        ans.extend(itertools.islice(commands,n))
    fns['prefix'](SimpleNamespace(kin=k,play=take))
    return ans

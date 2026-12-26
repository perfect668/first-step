"""Development-only comparison of updated models; do not use any formal case."""
from common7 import HERE,root,read,sha,dump
from lock7 import now


def select(o):
    assert not (o/'freeze.json').exists() and not (o/'formal').exists()
    trials = ['online','regular']
    options = {k:read(o/'training'/k/'choice.json')['best'] for k in trials}
    reference,candidate = [read(o/'training'/k/'training.json') for k in trials]
    for attr in ['order','training','validation','code','initial','counts']:
        assert reference[attr]==candidate[attr]
    for k in ('seed','batch','beta','lr','dagger','blind'):
        assert reference['settings'][k]==candidate['settings'][k]
    assert not reference['settings']['blind'] and reference['settings']['dagger']==['round1']
    assert all(candidate['settings'][k]==v for k,v in read(HERE/'config/regularized.json').items())
    picked = max(options,key=lambda k:options[k]['rank'])
    check = dict(utc=now(),protocol=sha(HERE/'protocol7.json'),recipe=sha(HERE/'config/regularized.json'),
        selected=picked,options=options,closed_loop_validation=read(o/'dataset.json')['validation'],
        comment='Development additional fit after observing higher nominal cover error. '
                'Same labeled rows. Compare closed-loop validation with the original lexicographic ranking.')
    p = o/'selection.json'
    if p.is_file():
        assert read(p)['selected']==picked and read(p)['options']==options
    else:
        dump(p,check)
    return picked


if __name__=='__main__':
    print(select(root()))

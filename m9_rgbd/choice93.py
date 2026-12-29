"""Training-only operating point selection. Same two sweeps and objective for all masks."""
from common9 import Z,rows,read,table,dump
import numpy as np
from pathlib import Path

def loss(row):
    # Equal importance for the two grasp types. Convert angle in degrees
    # to an error at an 8 mm offset. Use a modest tail and tangential term.
    def component(s):
        value=lambda k:float(row[k+'_'+s])
        return value('normal_abs')+value('approach_abs')+.2*value('midpoint')+8*np.deg2rad(value('angle'))
    return .75*component('median')+.25*component('p95')

def rank():
    results=[]
    for tag in ('sweep2','mix2'):
        p=Z/'dev'/tag
        data=[x for x in rows(p/'summary.csv') if x['mode']=='VB']
        log=read(p/'method.json')
        assert all(x['pool']=='train' and x['step']=='track' for x in data)
        for par in {x['variant'] for x in data}:
            a,b=sorted((x for x in data if x['variant']==par),key=lambda x:x['grasp'])
            assert (int(a['n']),int(b['n']))==(46,61)
            score=(loss(a)+loss(b))/2
            results.append(dict(tag=tag,variant=par,score=score,first=loss(a),second=loss(b),
                static_first=a['static_window'],static_second=b['static_window'],weights=log['parameters'][par]))
    results.sort(key=lambda x:(x['score'],x['variant'],x['tag']))
    table(Z/'dev/train_choice.csv',results)
    for r in results[:6]:print(r['variant'],*(round(r[k],4) for k in ('score','first','second')),r['static_first'],r['static_second'])
    print('Selected',results[0])
    return results[0]
if __name__=='__main__':rank()

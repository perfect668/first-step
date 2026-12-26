"""Verify fixed assets and M0–M6. Separate experiment and pre-comparison locks."""
import time,subprocess,sys
from common7 import PARENT,BASE,HERE,sha,read,dump,root


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())


def base():
    from lock6 import snapshot,check
    s = snapshot()
    assert s['hashes']==read(BASE/'m6/evidence/lock.json')['hashes']
    assert check(BASE,HERE/'base7.json')==len(read(HERE/'base7.json'))
    return dict(parent=PARENT,prior=sha(HERE/'base7.json'),split=sha(HERE/'split.json'),
                assets=s['assets'],enjade=s['enjade'],care=s['care'])


def init(o):
    target = o/'start.json'
    assert not target.exists()
    dump(target,dict(utc=now(),root=str(o),base=base()))
    print('Verified M0–M6 and split',read(target))


def verify(o):
    assert read(o/'start.json')['base']==base()


if __name__=='__main__':
    init(root()) if sys.argv[1]=='init' else verify(root())

"""Validate inherited assets and compare policy code before and after firing the trials."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from assess import save

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
M4 = REPO/'m4'
BASE = M4/'evidence'


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def inherited(parent,manifest):
    d = json.loads(manifest.read_text())
    for name,digest in d.items():
        assert sha(parent/name)==digest, name
    return len(d)


def main(out):
    cfg = json.loads((M4/'config.json').read_text())
    files = ['motion.py','episode.py','pinch.py','policy.py','regrasp.py','screen.py','checks.py',
             'deformation.py','score.py','audit.py','intersect.cc','vertical.cc','preflight.py','trials.sh','offset.py']
    meta = dict(parent='e10b80a2d428dedb4e7f282c3e5daf8c85cf9a87',care_commit=cfg['care_commit'],
                inherited_files=inherited(REPO,BASE/'inputs.json'),
                care_files=inherited(Path(cfg['care_root']),BASE/'assets.json'),
                s0_sha256=sha(BASE/'S0.npz'),m4_inputs=sha(BASE/'inputs.json'),
                m4_assets=sha(BASE/'assets.json'),run=str(out),policy={k:sha(HERE/k) for k in files})
    path = out/'locked.json'
    if '--check' in sys.argv:
        assert meta==json.loads(path.read_text())
        print('Unchanged policy, M4 inputs and CareSpace assets.')
    else:
        save(path,meta)


if __name__=='__main__':
    main(Path(sys.argv[1]))

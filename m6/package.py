"""Build an offline M6 review from the staged Git tree. Run in a Git checkout."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT)


def pack():
    locked = 'm6/base.json'
    tree = git('write-tree').decode().strip()
    deps = list(json.loads(git('show',tree+':'+locked)))
    target = ROOT/'M6_review.zip'
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        work = Path(tmp)
        archive = work/'tree.zip'
        git('archive','--format=zip','-o',str(archive),tree,'m6',*deps)
        path = work/target.name
        def put(z, name, data):
            info = ZipInfo(name, date_time=(2026,12,26,0,0,0))
            info.create_system = 3
            info.external_attr = (0o100755 if name.endswith('.sh') else 0o100644)<<16
            z.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
        with ZipFile(archive) as source, ZipFile(path,'w') as z:
            names = sorted(n for n in source.namelist() if not n.endswith('/'))
            assert set(names)==set(deps+[n for n in names if n.startswith('m6/')])
            assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in names)
            assert not any(n.endswith(('raw.npz','.so','.pyc','.env','.pem','.zip')) for n in names)
            rows = []
            for name in names:
                data = source.read(name)
                rows.append(sha256(data).hexdigest()+'  '+name+'\n')
                put(z,name,data)
            put(z,'SHA256SUMS',''.join(rows).encode())
        with ZipFile(path) as z:
            assert z.testzip() is None
            z.extractall(work)
        for row in (work/'SHA256SUMS').read_text().splitlines():
            h,name = row.split('  ',1)
            assert sha256((work/name).read_bytes()).hexdigest()==h
        subprocess.run([sys.executable,'-B','m6/verify6.py'],cwd=work,check=True)
        print(len(names),'files,',path.stat().st_size,'bytes, SHA256',sha256(path.read_bytes()).hexdigest())
        path.replace(target)


if __name__=='__main__':
    pack()

"""Build the offline review from Git's staged bytes. Run from a checkout with NumPy."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
SEAL = 'm7/evidence/sha256.json'
LIMIT = 98*2**20


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT)


def source(tree,work):
    prior = json.loads(git('show',tree+':m7/base7.json'))
    deps = sorted(set(prior)|{'m6/evidence/sha256.json'}|{
        'm6/evidence/'+k+'/A/masks.npz' for k in ('standard','minus10','minus20','plus10','plus20')})
    path = work/'staged.zip'
    git('archive','--format=zip','-o',str(path),tree,'m7',*deps)
    with ZipFile(path) as z:
        data = {k:z.read(k) for k in sorted(z.namelist()) if not k.endswith('/')}
    assert all(sha256(data[k]).hexdigest()==h for k,h in prior.items())
    assert set(deps)=={n for n in data if not n.startswith('m7/')}
    assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in data)
    for n in data:
        assert not n.endswith(('raw.npz','.so','.pyc','.env','.pem','.zip','.log')),n
        assert '/.git/' not in n and '/__pycache__/' not in n
        assert len(data[n])<LIMIT,n
    for n in ['README.md','METHODS.md','CAMERAS.md','models/models.json','evidence/index.html',
              'evidence/media/rgbd.mp4','evidence/report.json','evidence/cameras/summary.json']:
        assert 'm7/'+n in data,n
    return data


def seal(data):
    return {k[3:]:sha256(v).hexdigest() for k,v in data.items() if k.startswith('m7/') and k!=SEAL}


def write(path,items):
    def put(z,name,buf):
        item = ZipInfo(name,date_time=(2026,12,26,0,0,0))
        item.create_system = 3
        item.external_attr = (0o100755 if name.endswith('.sh') else 0o100644)<<16
        z.writestr(item,buf,compress_type=ZIP_DEFLATED,compresslevel=7)
    receipt = 'SHA256SUMS' if path.stem=='M7_complete' else 'SHA256SUMS_'+path.stem
    with ZipFile(path,'w') as z:
        hashes = []
        for name,body in items.items():
            put(z,name,body)
            hashes.append(sha256(body).hexdigest()+'  '+name+'\n')
        put(z,receipt,''.join(hashes).encode())
    with ZipFile(path) as z:
        assert z.testzip() is None
        for line in z.read(receipt).decode().splitlines():
            digest,name = line.split('  ',1)
            assert sha256(z.read(name)).hexdigest()==digest
    print(path.name,len(items),path.stat().st_size,sha256(path.read_bytes()).hexdigest(),flush=True)
    return path


def group(name):
    # The viewer needs the media and linked files only. Other groups are for
    # independent numerical checks after extracting into the same directory.
    if name.startswith('m7/evidence/'):
        n = name[len('m7/evidence/'):]
        if n.startswith(('formal/','pretest/')):
            return 'traces'
        if (n.startswith(('media/','cameras/sample/','cameras/keyframes/')) or
                n.endswith(('.png','.jpg','.html','.csv')) or
                n in ['report.json','sha256.json','cameras/replacement.json']):
            return 'review'
    return 'records'


def package(manifest,output,combined):
    tree = git('write-tree').decode().strip()
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        data = source(tree,work)
        if manifest:
            target = ROOT/SEAL
            target.write_bytes((json.dumps(seal(data),indent=2,ensure_ascii=False)+'\n').encode())
            print(target,len(seal(data)),'files. Stage this manifest before packaging.')
            return
        assert json.loads(data[SEAL])==seal(data),'Staged files changed. Regenerate and stage the manifest.'
        result = []
        if combined:
            result.append(write(work/'M7_complete.zip',data))
        else:
            for key in ['review','records','traces']:
                items = {n:v for n,v in data.items() if group(n)==key}
                assert items
                p = write(work/('M7_'+key+'.zip'),items)
                assert p.stat().st_size<LIMIT,p
                result.append(p)
        extract = work/'check'
        for p in result:
            with ZipFile(p) as z:
                z.extractall(extract)
        assert all((extract/n).read_bytes()==v for n,v in data.items())
        subprocess.run([sys.executable,'-B','m7/verify7.py'],cwd=extract,check=True)
        output.mkdir(parents=True,exist_ok=True)
        for p in result:
            dest = output/p.name
            dest.write_bytes(p.read_bytes())
            assert dest.read_bytes()==p.read_bytes()


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--manifest',action='store_true')
    p.add_argument('--combined',action='store_true')
    p.add_argument('--output',type=Path,default=ROOT)
    a = p.parse_args()
    if a.combined and a.output.resolve()==ROOT:
        p.error('Choose --output outside the Git repository for the full local archive')
    package(a.manifest,a.output,a.combined)

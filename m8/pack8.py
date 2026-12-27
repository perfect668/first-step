"""Seal the light, portable package from the project checkout. Never package image archives or model checkpoints."""
import argparse, hashlib, json, zipfile, subprocess, sys, tempfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
LIMIT=100*1024**2

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()

def sources():
    for p in sorted(HERE.rglob('*')):
        rel=p.relative_to(HERE)
        if p.is_dir() or '__pycache__' in rel.parts or p.name=='sha256sums.txt':continue
        if p.suffix.lower() in ('.pyc','.pyo','.so'):continue
        if p.is_symlink() or p.suffix.lower() in ('.pt','.pth','.bin','.zip','.tar','.env') or p.stat().st_size>=LIMIT:
            raise ValueError(p)
        if any(s.startswith('.') for s in rel.parts) and p.name not in ('.gitattributes','.gitignore'):
            raise ValueError(p)
        yield p

def package(args):
    manifest=HERE/'sha256sums.txt'
    documents=list(sources())
    payload=''.join(sha(x)+'  '+x.relative_to(HERE).as_posix()+'\n' for x in documents)
    manifest.write_text(payload,encoding='utf-8',newline='\n')
    subprocess.run([sys.executable,'-B',str(HERE/'verify8.py')],check=True)
    lock=json.loads((HERE/'evidence/freeze.json').read_text(encoding='utf-8'))
    extra=[BASE/'m4/config.json']
    for k,h in lock['m7'].items():
        assert not Path(k).is_absolute() and '..' not in Path(k).parts
        p=BASE/'m7'/k
        assert sha(p)==h
        extra.append(p)
    tozip=sorted(documents+[manifest]+extra)
    archive=args.out.resolve()
    assert archive.suffix=='.zip' and HERE not in archive.parents
    archive.parent.mkdir(exist_ok=True,parents=True)
    tmp=archive.with_suffix('.zip.new')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as z:
        for p in tozip:
            info=zipfile.ZipInfo(p.relative_to(BASE).as_posix(),date_time=(2026,12,27,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.create_system=3
            info.external_attr=0o100644<<16
            z.writestr(info,p.read_bytes(),compresslevel=8)
    size=tmp.stat().st_size
    print('ZIP_BYTES',size,'members',len(tozip),'SHA256',sha(tmp),flush=True)
    if size>=LIMIT and archive.parent==BASE:raise ValueError('Use --out outside git and keep only light items in git')
    if not args.skip_extract:
        with tempfile.TemporaryDirectory(prefix='review8-') as dest:
            with zipfile.ZipFile(tmp,'r') as z:
                assert z.testzip() is None
                z.extractall(dest)
            subprocess.run([sys.executable,'-B','m8/verify8.py'],cwd=dest,check=True)
    tmp.replace(archive)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--out',type=Path,default=BASE/'M8_review.zip')
    a.add_argument('--skip-extract',action='store_true')
    package(a.parse_args())

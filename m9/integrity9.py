"""Read-only verification by default. Only an explicit --build creates an index."""
from pathlib import Path
import hashlib,sys,argparse

DEFAULT=Path(__file__).resolve().parent/'evidence'

def hashfile(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda:f.read(1024*1024),b''):h.update(buf)
    return h.hexdigest()

def index(folder,build=False):
    dest=folder/'SHA256SUMS'
    if build:
        rows=[]
        for f in sorted(folder.rglob('*'),key=lambda u:u.relative_to(folder).as_posix()):
            if f.is_file() and f!=dest and not f.name.startswith('.'):
                rows.append(hashfile(f)+'  '+f.relative_to(folder).as_posix())
        dest.write_text('\n'.join(rows)+'\n',encoding='utf-8',newline='\n')
    size=0;names=set()
    for line in dest.read_text('utf-8').splitlines():
        signature,name=line.split('  ',1)
        p=(folder/name).resolve()
        if not p.is_relative_to(folder.resolve()) or name in names or hashfile(p)!=signature:
            raise ValueError(name)
        names.add(name)
        size+=p.stat().st_size
    current={p.relative_to(folder).as_posix() for p in folder.rglob('*')
             if p.is_file() and p!=dest and not p.name.startswith('.')}
    if names!=current or not names:raise ValueError(current.symmetric_difference(names))
    return dict(files=len(names),bytes=size,sha256=hashfile(dest))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder',type=Path,nargs='?',default=DEFAULT)
    ap.add_argument('--build',action='store_true')
    a=ap.parse_args()
    print(index(a.folder,a.build))

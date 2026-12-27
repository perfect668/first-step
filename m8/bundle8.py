"""Server-only portable inference bundle, with pinned weights and one anonymized RGB."""
from common8 import *
import zipfile

def main():
    target=R/'portable'
    target.mkdir(exist_ok=True,parents=True)
    dest=target/'M8_single.zip'
    lock=read(A/'freeze.json')
    assert sha(R/'weights/visual.pt')==lock['weights']
    files={n:E/n for n in ['model8.py','input8.py','infer8.py','requirements-infer8.txt','INFERENCE.md']}
    files.update({DINO.name:DINO,'visual.pt':R/'weights/visual.pt','calibration.json':R/'calibration.json',
                  'frame.png':A/'check_4175.png'})
    items={k:sha(p) for k,p in files.items()}
    assert items[DINO.name]==DINO_SHA
    assert all(items[k]==h for k,h in read(A/'standalone/check.json')['files'].items())
    with zipfile.ZipFile(dest,'w') as z:
        for k,p in files.items():
            meta=zipfile.ZipInfo(k,date_time=(2026,12,27,0,0,0))
            meta.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(meta,p.read_bytes(),compresslevel=5)
        z.writestr(zipfile.ZipInfo('sha256sums.txt',date_time=(2026,12,27,0,0,0)),
              ''.join(f'{h}  {k}\n' for k,h in items.items()).encode())
    import hashlib
    with zipfile.ZipFile(dest,'r') as z:
        assert z.testzip() is None
        for k,h in items.items():assert hashlib.sha256(z.read(k)).hexdigest()==h
    dump(A/'inference_bundle.json',dict(path=str(dest),sha256=sha(dest),bytes=dest.stat().st_size,
               files=items,original_dino=DINO_URL))
    print('INFERENCE_BUNDLE_OK',dest,sha(dest))
if __name__=='__main__':main()

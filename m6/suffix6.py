"""Lossless storage for extra post-hoc branches that replay a saved prefix."""
from pathlib import Path
import argparse
import shutil
import numpy as np
from lock6 import keep,read,sha


def expand(folder,base,output):
    record = read(folder/'prefix.json')
    assert sha(base)==record['source_sha256']
    assert not output.exists(),output
    with np.load(base) as src, np.load(folder/'suffix.npz') as tail:
        n = record['start']
        rows = {}
        for field in record['order']:
            prefix = src[field][:n].astype(tail[field].dtype,copy=False)
            rows[field] = np.concatenate([prefix,tail[field]])
        assert rows['tick'][n]==record['tick']
        with output.open('xb') as f:
            np.savez(f,**rows)
    assert sha(output)==record['original_sha256']


def store_fork(folder,dest,base,tick):
    # Only the extra, never the primary, counterfactuals use this format.
    # Run the complete checks on a full temporary trajectory before this step.
    dest.mkdir()
    n = tick-1440
    with np.load(folder/'raw.npz') as z,np.load(base) as src:
        assert z['tick'][n]==tick
        suffix = {}
        for field in z.files:
            v = z[field]
            np.testing.assert_array_equal(v[:n+1],src[field][:n+1],err_msg=field)
            suffix[field] = v[n:]
        np.savez_compressed(dest/'suffix.npz',**suffix)
        keep(dest/'prefix.json',dict(start=n,tick=tick,order=z.files,source='B/raw.npz',
                                  source_sha256=sha(base),original_sha256=sha(folder/'raw.npz')))
    # Assert byte-for-byte reversibility before releasing the temporary copy.
    expand(dest,base,folder/'reassembled.npz')
    for p in folder.iterdir():
        if p.name not in ('raw.npz','reassembled.npz'):
            assert p.is_file()
            shutil.copyfile(p,dest/p.name)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path,help='Extra branch containing suffix.npz and prefix.json')
    p.add_argument('baseline',type=Path,help='B/raw.npz of this offset')
    p.add_argument('output',type=Path,help='New path for the reconstructed raw.npz')
    args = p.parse_args()
    expand(args.folder,args.baseline,args.output)
    print('Reconstructed',sha(args.output),args.output)

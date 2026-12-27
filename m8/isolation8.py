"""Post-hoc verifier run only after the isolated inference process exits."""
import sys,shutil
from common8 import *
def check(box):
    expected=['frame.png','calibration.json','dinov2_vits14_pretrain.pth','model8.py','input8.py','infer8.py','visual.pt']
    assert sorted(p.name for p in box.iterdir() if p.is_file())==sorted(expected)
    assert all(not p.is_symlink() for p in box.iterdir())
    out=box/'result'
    result=load(out/'mesh.npz')
    receipt=read(out/'receipt.json')
    assert receipt['rgb_sha']==sha(A/'check_4175.png')
    assert receipt['weights_sha']==sha(R/'weights/visual.pt')
    assert receipt['calibration_sha']==sha(R/'calibration.json')
    assert receipt['backbone_sha']==sha(DINO)
    mesh=load(A/'mesh.npz')
    np.testing.assert_array_equal(result['faces'],mesh['faces'])
    np.testing.assert_array_equal(result['ids'],np.arange(1891))
    t=read(R/'calibration.json')['T_bed_optical']
    np.testing.assert_array_equal(t,result['T_bed_optical'])
    T=np.asarray(t)
    points=result['vertices']
    np.testing.assert_allclose(result['camera']@T[:3,:3].T+T[:3,3],points,atol=3.e-7)
    lines=(out/'blanket.obj').read_text().splitlines()
    v=np.array([line.split()[1:] for line in lines if line.startswith('v ')],dtype='f')
    f=np.array([line.split()[1:] for line in lines if line.startswith('f ')],dtype='i')-1
    np.testing.assert_array_equal(points,v)
    np.testing.assert_array_equal(result['faces'],f)
    record=read(R/'demo/inference.json')
    assert record['batch']==1 and record['training_sha']==receipt['weights_sha']
    offline=np.load(R/'demo/prediction.npy','r')[547]
    offset_mm=np.linalg.norm(points-offline,axis=1)*1000
    np.testing.assert_array_equal(points,offline)
    receipt.update(single_vs_offline_mm=float(offset_mm.mean()),single_vs_offline_max_mm=float(offset_mm.max()),
                   working_dir=str(box),files={x:sha(box/x) for x in expected},
                   outputs={p.name:sha(p) for p in out.iterdir() if p.is_file()})
    dest=A/'standalone'
    dest.mkdir(exist_ok=True)
    for name in ('mesh.npz','overlay.png','blanket.obj','receipt.json'):
        shutil.copyfile(out/name,dest/name)
    dump(dest/'check.json',receipt)
    print('ISOLATED_OK',receipt['median_ms'],receipt['p95_ms'],float(offset_mm.max()))

if __name__=='__main__':check(Path(sys.argv[1]))

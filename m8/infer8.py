"""Predict a bed-frame mesh from a single RGB file. No simulation imports.

Only input8.py, model8.py, this file, the two checkpoints and a static
calibration are needed. In particular the rest mesh is not an inference input.
"""
from pathlib import Path
from time import perf_counter
from contextlib import nullcontext
import hashlib, json, argparse
import numpy as np
import cv2
import torch
from model8 import Dino,Cloth,normal,to_bed,camera_units
from input8 import image392,affine,project
cv2.setNumThreads(1)

def topology():
    v=np.arange(61*31,dtype=np.int32).reshape(61,31)[:-1,:-1].reshape(-1,1)
    return np.r_[v+[0,31,1],v+[31,32,1]].astype('i4')

def get_image(path):
    x=cv2.imdecode(np.frombuffer(Path(path).read_bytes(),'u1'),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if x is None:raise ValueError('Cannot decode image')
    return cv2.cvtColor(x,cv2.COLOR_BGR2RGB)

def rectified(rgb,cal):
    coef=np.asarray(cal.get('coefficients',[]),'d')
    if coef.size and np.any(coef):
        if cal['distortion'] not in ('brown5','brown8','brown_conrady','brown') or coef.size not in (5,8):
            raise ValueError('Only forward Brown distortion with 5 or 8 coefficients is supported.')
        return cv2.undistort(rgb,np.array(cal['K'],'d'),coef)
    return rgb

def wire(rgb,bed,cal,color=(68,246,221),width=2):
    """Diagnostic x-ray of the estimate. No ground-truth occlusion information."""
    grid=np.asarray(bed,dtype='d').reshape(61,31,3)
    pts,z=project(grid,np.asarray(cal['K']),np.linalg.inv(np.asarray(cal['T_bed_optical'])))
    if np.any(z<=0):raise ValueError('Vertex behind the camera')
    pts=np.rint(4*pts).astype(np.int32)
    main=[np.ascontiguousarray(x) for side in (pts,pts.transpose(1,0,2)) for x in side]
    outer=[np.ascontiguousarray(x) for x in [pts[0],pts[-1],pts[:,0],pts[:,-1]]]
    img=rgb.copy()
    cv2.polylines(img,main,False,(12,37,51),width+1,cv2.LINE_AA,shift=2)
    img=cv2.addWeighted(img,.47,rgb,.53,0)
    cv2.polylines(img,main,False,color,width,cv2.LINE_AA,shift=2)
    img=cv2.addWeighted(img,.73,rgb,.27,0)
    cv2.polylines(img,outer,False,(10,30,45),width+4,cv2.LINE_AA,shift=2)
    cv2.polylines(img,outer,False,color,width+1,cv2.LINE_AA,shift=2)
    return img

def sha_file(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

class Estimator:
    def __init__(self,weights,dino,calibration,device=None):
        self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.amp=self.device.type=='cuda' and torch.cuda.is_bf16_supported()
        self.cal=cal=json.loads(Path(calibration).read_text(encoding='utf-8'))
        K=np.asarray(cal['K'],'d')
        A=affine(cal['roi'])
        T=np.asarray(cal['T_bed_optical'],'d')
        if K.shape!=(3,3) or T.shape!=(4,4) or cal['unit']!='m':raise ValueError('Calibration shape or unit')
        np.testing.assert_allclose(A@K,cal['K392'],rtol=0,atol=1e-6)
        np.testing.assert_allclose(T[3],[0,0,0,1],rtol=0,atol=1e-6)
        np.testing.assert_allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-6)
        if np.linalg.det(T[:3,:3])<.99:raise ValueError('Reflected camera')
        self.T=torch.tensor(T,device=self.device,dtype=torch.float32)
        self.dino=Dino(dino).to(self.device)
        state=torch.load(weights,map_location='cpu',weights_only=True)
        self.model=Cloth()
        self.model.load_state_dict(state['state'],strict=True)
        self.model.eval().requires_grad_(False).to(self.device)
        self.epoch=state['epoch']
        self.faces=topology()

    @torch.inference_mode()
    def batch392(self,rgb8):
        # Every output depends exclusively on its own image and the fixed rig.
        x=normal(torch.as_tensor(rgb8,device=self.device))
        with torch.autocast('cuda',dtype=torch.bfloat16) if self.amp else nullcontext():
            z=self.dino(x)
            y=self.model(z)
        return to_bed(y,self.T),camera_units(y)

    def predict(self,rgb):
        image=image392(rectified(rgb,self.cal),self.cal)
        bed,cam=self.batch392(image[None])
        return bed[0].cpu().numpy(),cam[0].cpu().numpy()

def save_obj(path,vertices,faces):
    with path.open('w',encoding='ascii',newline='\n') as h:
        h.write('# M8 estimated blanket in bed coordinates, metres\n')
        np.savetxt(h,vertices,fmt='v %.9g %.9g %.9g')
        np.savetxt(h,faces+1,fmt='f %d %d %d')

def run(a):
    if a.out.exists() and any(a.out.iterdir()):raise FileExistsError(a.out)
    started=perf_counter()
    torch.set_num_threads(a.cpu_threads)
    estimator=Estimator(a.weights,a.dino,a.calibration,a.device)
    rgb=get_image(a.rgb)
    init=perf_counter()-started
    p=perf_counter()
    xyz,cam=estimator.predict(rgb)
    cold=perf_counter()-p
    faces=estimator.faces
    assert xyz.shape==cam.shape==(1891,3) and faces.shape==(3600,3)
    assert np.isfinite(xyz).all()
    a.out.mkdir(exist_ok=True,parents=True)
    cal=estimator.cal
    np.savez_compressed(a.out/'mesh.npz',vertices=xyz,faces=faces,camera=cam,K=cal['K'],
                        T_bed_optical=cal['T_bed_optical'],ids=np.arange(len(xyz)),units='m')
    save_obj(a.out/'blanket.obj',xyz,faces)
    display=wire(rectified(rgb,cal),xyz,cal)
    (a.out/'overlay.png').write_bytes(cv2.imencode('.png',display[:,:,::-1])[1].tobytes())
    report=dict(rgb_sha=sha_file(a.rgb),calibration_sha=sha_file(a.calibration),
         weights_sha=sha_file(a.weights),backbone_sha=sha_file(a.dino),epoch=estimator.epoch,
         device=str(estimator.device),accelerator=torch.cuda.get_device_name() if estimator.amp else None,
         torch=str(torch.__version__),bf16=estimator.amp,init_s=init,cold_ms=1000*cold,
         n=len(xyz),triangles=len(faces),workspace='bed',unit='m',
         overlay='rectified RGB, full projected grid including hidden vertices')
    if a.benchmark>0:
        elapsed=[]
        for i in range(15+a.benchmark):
            start=perf_counter()
            v,c=estimator.predict(rgb)
            if i>=15:elapsed.append((perf_counter()-start)*1000)
            if i in (0,14,a.benchmark+14):
                np.testing.assert_allclose(v,xyz,atol=2e-6,rtol=0)
        report.update(warmup=15,measured=len(elapsed),median_ms=float(np.median(elapsed)),
             p95_ms=float(np.quantile(elapsed,.95)),timing='decoded RGB8 to CPU arrays; no disk I/O or drawing',
             times_ms=elapsed)
    (a.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k!='times_ms'}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['rgb','calibration','weights','dino','out']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--benchmark',type=int,default=0)
    p.add_argument('--device',choices=['cpu','cuda'])
    p.add_argument('--cpu-threads',type=int,default=4)
    run(p.parse_args())

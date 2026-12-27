"""One local M8 service. The request is exactly one unannotated 1080p RGB8 image."""
import socket, struct, time, os
import numpy as np
from common9 import FILES, SENSOR, Z, E, hashes, dump, utc, sha, array_sha

HEADER=struct.Struct('<d32s')
SHAPE=(1080,1920,3)

def receive(s,a):
    v=memoryview(a).cast('B')
    while v:
        n=s.recv_into(v)
        if not n:raise EOFError('truncated image or geometry')
        v=v[n:]

def predict(rgb):
    assert rgb.dtype==np.uint8 and rgb.shape==SHAPE and rgb.flags.c_contiguous
    q=np.empty((1891,3),'<f4')
    buf=bytearray(HEADER.size)
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as s:
        s.settimeout(240.)
        s.connect(str(SENSOR))
        s.sendall(memoryview(rgb).cast('B'))
        receive(s,buf)
        receive(s,q)
    elapsed,code=HEADER.unpack(buf)
    assert np.isfinite(q).all()
    return q,elapsed,code.hex()

def serve():
    import torch
    from infer8 import Estimator, image392
    torch.set_num_threads(1)
    start=time.perf_counter()
    proof=hashes()
    est=Estimator(FILES['weights'],FILES['dino'],FILES['calibration'],'cuda')
    assert est.amp and est.epoch==34 and not any(est.cal.get('coefficients',[]))
    assert est.cal['roi']==[420,0,1080] and est.cal['version']=='rig-v2'
    rgb=np.zeros(SHAPE,'u1')
    for _ in range(5):
        q,_=est.predict(rgb)
        assert q.shape==(1891,3) and q.dtype==np.float32 and np.isfinite(q).all()
    setup=time.perf_counter()-start
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as listener:
        listener.bind(str(SENSOR))
        os.chmod(SENSOR,0o600)
        listener.listen(16)
        run=dict(start=utc(),setup_s=setup,pid=os.getpid(),torch=str(torch.__version__),
                 bf16=est.amp,batch=1,gpu=torch.cuda.get_device_name(),artifacts=proof,
                 source=sha(__file__),inference=sha(E/'infer8.py'),epoch=est.epoch,
                 warmup=5,faces_sha=array_sha(np.ascontiguousarray(est.faces)))
        dump(Z/'eye.json',run)
        print('READY',run,flush=True)
        count=0
        try:
            while True:
                con,_=listener.accept()
                with con:
                    try:
                        con.settimeout(120.)
                        receive(con,rgb)
                        start=time.perf_counter()
                        q,_=est.predict(rgb)
                        ms=(time.perf_counter()-start)*1000
                        crop=array_sha(image392(rgb,est.cal))
                        con.sendall(HEADER.pack(ms,bytes.fromhex(crop)))
                        con.sendall(np.ascontiguousarray(q,'<f4'))
                        count+=1
                        if count%250==0:print('IMAGES',count,utc(),flush=True)
                    except (EOFError,BrokenPipeError,ConnectionResetError,TimeoutError) as err:
                        print('disconnected',err,flush=True)
        finally:
            SENSOR.unlink(missing_ok=True)
            print('TOTAL',count,utc(),flush=True)

if __name__=='__main__':
    import signal
    def stop(*_):raise SystemExit(0)
    signal.signal(signal.SIGTERM,stop)
    serve()

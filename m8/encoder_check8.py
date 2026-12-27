"""Optional parity test against a pinned, separate reference checkout of DINOv2."""
import argparse,sys,torch,hashlib
from common8 import *
from model8 import Dino,Cloth,normal
REV='7764ea0f912e53c92e82eb78a2a1631e92725fc8'
REF={
    "dinov2/models/vision_transformer.py": "34694244ae4e6467a4aa315180a89b323336bf0b",
    "dinov2/layers/__init__.py": "d640d145fbfb8993d6e7ceec4eb22b5b0a3e62fa",
    "dinov2/layers/dino_head.py": "0ace8ffd6297a1dd480b19db407b662a6ea0f565",
    "dinov2/layers/layer_scale.py": "0b38971302b3c8fb3d4c05a5f0912fafe0e80816",
    "dinov2/layers/mlp.py": "bbf9432aae9258612caeae910a7bde17999e328e",
    "dinov2/layers/patch_embed.py": "8b7c0804784a42cf80c0297d110dcc68cc85b339",
    "dinov2/layers/swiglu_ffn.py": "340cee356cb4ad7cb3c8bbefa121f39f7c4e5c6f",
    "dinov2/layers/block.py": "7e83b71ccb428ca099d2d1d49933dc837faeecfa",
    "dinov2/layers/attention.py": "f1d3dabf14ffbd5eb68c3c16edc56d0da19b1265",
    "dinov2/layers/drop_path.py": "1d640e0b969b8dcba96260243473700b4e5b24b5",
    "LICENSE": "5471dc10377b76db85a2feca7a99a7eef4980ba8"
}

def check(src):
    for k,h in REF.items():
        b=(src/k).read_bytes()
        assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\x00'+b).hexdigest()==h,k
    sys.path.insert(0,str(src))
    from dinov2.models.vision_transformer import vit_small
    torch.set_num_threads(3)
    weights=torch.load(DINO,weights_only=True,map_location='cpu')
    ref=vit_small(patch_size=14,img_size=518,init_values=1.0,block_chunks=0)
    ref.load_state_dict(weights,strict=True)
    ref.eval()
    new=Dino(DINO)
    images=cached('train')[[0,138,547,758]]
    results=[]
    with torch.inference_mode():
        for device in ('cpu','cuda'):
            x=normal(torch.tensor(images,device=device))
            ref.to(device)
            new.to(device)
            with torch.autocast(device,dtype=torch.bfloat16,enabled=device=='cuda'):
                first=ref.forward_features(x)['x_norm_patchtokens']
                second=new(x)
            error=(first-second).abs()
            out=dict(device=device,amp=device=='cuda',shape=list(first.shape),count=first.numel(),
                max=float(error.max()),mean=float(error.mean()),different=int((error>0).sum()))
            print(out,flush=True)
            results.append(out)
            assert first.shape==(4,784,384)
            torch.testing.assert_close(first,second,atol=1.e-5,rtol=1.e-5)
    dump(A/'encoder.json',dict(commit=REV,source='https://github.com/facebookresearch/dinov2',git_blobs=REF,
        sha256=sha(DINO),ticks=[1440,2130,4175,5230],episode='teacher/tr00',results=results))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--reference',type=Path,required=True,help='Directory with dinov2/{models,layers} source at the pinned revision')
    check(p.parse_args().reference.resolve())

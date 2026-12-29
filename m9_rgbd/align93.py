"""Tick convention, native optical-Z and exact pre-H.264 pixels, tr00 only."""
from rig93 import *
from common9 import Z, O, RGBD, load,dump,table,sha
from geometry7 import register,pixels,transform
from streams7 import read_rgb, DepthReader
from PIL import Image

def check():
    key='teacher/tr00'
    src=O/key
    a=RGBD/'rig-v2/control'/key
    cal=load(a/'calibration/poses.npz')
    state=load(src/'frames.npz')
    ticks=state['tick']
    np.testing.assert_array_equal(ticks,cal['tick'])
    cfg=settings()
    index=load(a/'index.npz')
    full=Render(src,cfg,state)
    live=Live(src,state['j'][0],state['gap'][0])
    depth={k:DepthReader(a/'observations'/(k+'.zst')) for k in (TD,HD)}
    tests=[1440,1665,1745,1785,1805,1815,1850,1970,2130,2475,2680,2775,3720,4085,4170,4175,4230,4355,4580,4735,5230]
    rows=[]
    for tick in tests:
        i=int(np.searchsorted(ticks,tick))
        assert ticks[i]==tick
        p=live.expose(tick,state['q'][i],state['j'][i],state['gap'][i])
        validate(p,'VB',tick)
        ref=full.frame(i,tick,state['q'][i])
        for k,v in p['views'].items():
            assert tick==index[k+'_tick'][i] and abs(index[k+'_stamp'][i]-p['exposure_s'])<=1e-12
            np.testing.assert_array_equal(v['K'],cal[k+'_K'])
            np.testing.assert_allclose(v['T'],cal[k+'_T_bed_optical'][i],rtol=0,atol=1.e-12)
            np.testing.assert_array_equal(live.r.eyes[k].extr[0],full.eyes[k].extr[i])
            x=v['raw']
            y=ref[k][0]
            assert np.array_equal(x,y),(tick,k,int(np.count_nonzero(x!=y)))
            dev,ch=k.rsplit('_',1)
            a0=cal[k+'_T_bed_optical'][0]
            xyz=state['q'][i]
            # Projection through actual float32 lens buffers, independently checked against stored FK.
            u=transform(cal[k+'_T_optical_bed'][i],xyz)
            u1=transform(live.r.eyes[k].extr[0].astype(float),xyz)
            ok=(u[:,2]>.1)
            delta=np.linalg.norm(pixels(u1[ok],cfg['devices'][dev][ch])-pixels(u[ok],cfg['devices'][dev][ch]),axis=1)
            assert delta.max()<.01
            row=dict(tick=tick,source_index=i,time_s=tick/120,phase=state['phase'][i],view=k,
                 height=x.shape[0],width=x.shape[1],live=array_sha(x),independent=array_sha(y),mismatch=0,
                 optical_shift_mm=1000*np.linalg.norm(v['T'][:3,3]-a0[:3,3]),
                 lens_hash=array_sha(live.r.eyes[k].extr[0]),max_px=float(delta.max()),
                 rgb_h264_mae='',rgb_h264_p95='',depth_diff_codes='',invalid='',registered='',valid_z='')
            if k in depth:
                raw=depth[k].at(i)
                np.testing.assert_array_equal(raw,x)
                reg=register(raw,cfg['devices'][dev])
                row.update(depth_diff_codes=0,invalid=int((~v['valid']).sum()),valid_z=int(v['valid'].sum()),
                         registered=int(np.isfinite(reg).sum()))
            else:
                rgb=read_rgb(a/'observations'/(k+'.mp4'),24,i,x.shape[:2])
                err=np.abs(rgb.astype('i2')-x)
                row.update(rgb_h264_mae=float(err.mean()),rgb_h264_p95=float(np.percentile(err,95)))
            rows.append(row)
        if tick in (1440,1805,1815,1850,3720,4175):
            out=Z/'qa'/str(tick)
            out.mkdir(exist_ok=True)
            np.savez_compressed(out/'images.npz',**{k:x['raw'] for k,x in p['views'].items()})
            for k in (TR,HR):
                Image.fromarray(p['views'][k]['raw']).save(out/(k+'.png'))
        print(tick,state['phase'][i],round(live.samples[-1]['render_ms'],1),flush=True)
    distinct={k:len({x['lens_hash'] for x in rows if x['view']==k}) for k in CHANNELS}
    assert distinct[TR]==distinct[TD]==1 and distinct[HR]==distinct[HD]>7
    table(Z/'qa/alignment.csv',rows)
    dump(Z/'qa/alignment.json',dict(episode=key,frames=len(tests),streams=len(rows),different_poses=distinct,
        head_range_mm=max(x['optical_shift_mm'] for x in rows),pixel_max=max(x['max_px'] for x in rows),
        rgb_decode_mae=np.mean([x['rgb_h264_mae'] for x in rows if x['view'] in [TR,HR]]),
        live=[dict(x) for x in live.samples],stored_poses=sha(a/'calibration/poses.npz')))
    print('ALIGNED',len(rows),distinct)
if __name__=='__main__':check()

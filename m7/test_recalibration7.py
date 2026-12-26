"""Optional server-side sensor checks using temporary data from teacher/tr00.

All nondefault optics used here are synthetic test inputs, not calibration.
This file neither changes the published capture nor advances physics.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from common7 import read,dump,root,sha
from capture7 import acquire,location,archive
from optics7 import settings,CONFIG
from sample7 import Sample,directory

EP = 'teacher/tr00'


def record(o,d,changes,mode,ticks):
    patch = d/(changes['version']+'.json')
    dump(patch,changes)
    cfg = settings(CONFIG,[patch])
    job = (o,d,EP,cfg,mode,ticks,0,None)
    count = acquire(job)
    where = location(d,cfg['version'],mode,EP,ticks)
    receipt = sha(where/'capture_complete.json')
    assert count==acquire(job)
    assert sha(where/'capture_complete.json')==receipt
    s = Sample(where,o)
    assert s.cfg==cfg and count==s.info['frames']
    return s


def top(o,d):
    # Modified units and invalid code. With identical optics, re-quantization
    # should agree with the original millimetre archive to within one code.
    patch = dict(version='top-only-units',devices=dict(orbbec_head=dict(enabled=False),
                 kinect_top=dict(depth=dict(unit_m=.0005,invalid=65535,source='test only'))))
    a = record(o,d,patch,'control',[1815,1825])
    b = Sample(directory(EP,archive=archive(o)),o)
    assert set(a.info['streams'])=={'kinect_top_depth','kinect_top_rgb'}
    for i,t in enumerate((1815,1820,1825)):
        raw = a.picture('kinect_top_depth',i)
        old = b.picture('kinect_top_depth',(t-1440)//5)
        np.testing.assert_array_equal(raw==65535,old==0)
        ok = raw!=65535
        assert ok.any() and (~ok).any()
        assert np.max(abs(raw[ok].astype('i4')-2*old[ok].astype('i4')))<=1
    data,meta = a.at(1820)
    assert set(meta['registration'])=={'kinect_top_depth_in_rgb_m'}
    z = data['kinect_top_depth_in_rgb_m']
    assert .49<np.nanmin(z)<np.nanmax(z)<4.51
    print('TOP_ONLY_OK',len(a.index['tick']),flush=True)


def head(o,d):
    patch = dict(version='head-only-delayed',render=dict(color_noise_sd=1.0),devices=dict(
        kinect_top=dict(enabled=False),orbbec_head=dict(
        rgb=dict(fps=15,time_offset_s=.015,source='test only',
                 distortion=dict(model='brown_conrady',coefficients=[-.025,.005,.0003,.0005,-.001])),
        depth=dict(latency_s=.1,noise_sigma_mm=1.5,dropout_probability=.07,source='test only',
                   distortion=dict(model='rational',coefficients=[.02,.003,.0001,-.0004,.0005,.004,.001,0])))))
    a = record(o,d,patch,'native',[1812,1844])
    rgb,dep = 'orbbec_head_rgb','orbbec_head_depth'
    assert set(a.info['streams'])=={rgb,dep}
    np.testing.assert_array_equal(a.index[rgb+'_tick'],[1818,1826,1834,1842])
    np.testing.assert_array_equal(a.index[dep+'_tick'],np.arange(1812,1845,4))
    raster = read(a.path/'calibration/raster.json')
    assert all(v['resample']!='none' for v in raster.values())
    try:
        a.at(1815,available=True)
        raise AssertionError('No stream has arrived at 1815.')
    except KeyError:
        pass
    data,meta = a.at(1820,available=True)
    assert meta['streams'][dep] is None and dep not in data
    assert meta['streams'][rgb]['tick']==1818 and data['tick']==1818
    data,meta = a.at(1830,available=True)
    assert meta['streams'][dep]['tick']==1816 and meta['streams'][rgb]['tick']==1826
    assert all(v['arrival_s']<=1830/120 for v in meta['streams'].values())
    assert not meta['registration'] and 'orbbec_head_depth_in_rgb_m' not in data
    assert set(meta['labels'])=={'1816','1826'}
    for t in (1816,1826):
        assert data[f't{t}_q'].shape==(1891,3) and data[f't{t}_tick']==t
        assert not data[f't{t}_has_next'] and np.isnan(data[f't{t}_command']).all()
    assert (data[dep]==0).any() and (data[dep]>0).any()
    print('HEAD_ASYNC_OK',len(a.index['tick']),flush=True)


if __name__=='__main__':
    with TemporaryDirectory(prefix='m7-sensor-') as tmp:
        top(root(),Path(tmp))
        head(root(),Path(tmp))

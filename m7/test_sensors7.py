"""Portable acquisition unit tests. Run with python -B m7/test_sensors7.py."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from common7 import HERE,read,load
from geometry7 import register,pose,transform,pixels,rays
from streams7 import DepthWriter,DepthReader
from timeline7 import schedule,timeline


class Sensors(unittest.TestCase):
    def setUp(self):
        self.cfg = read(HERE/'config/cameras.json')

    def test_lossless_u16(self):
        with TemporaryDirectory() as td:
            out = Path(td)/'depth.zst'
            shape = (17,29)
            w = DepthWriter(out,shape,24,self.cfg['render'])
            rng = np.random.default_rng(7)
            z = rng.integers(0,65536,(37,*shape),dtype='u2')
            z[:,0,:2] = [0,65535]
            z[5:15] = z[4]
            z[31:33] = np.arange(29,dtype='u2')*250
            for d in z:
                w.write(d)
            result = w.finish()
            self.assertEqual(result['frames'],37)
            r = DepthReader(out)
            for i in rng.permutation(len(z)):
                np.testing.assert_array_equal(r.at(i),z[i])
            with self.assertRaises(IndexError):
                r.at(37)

    def test_native_grid_and_availability(self):
        c = self.cfg
        s,t,u = schedule(c,'native',1440,5230,[1812,2780])
        self.assertEqual(len(t),243)
        np.testing.assert_array_equal(t,np.arange(1812,2781,4))
        np.testing.assert_array_equal(u,np.arange(1815,2781,5))
        for key,m in s.items():
            k = np.searchsorted(m['arrival'],u/120+1.e-12,'right')-1
            np.testing.assert_array_equal(m['tick'][k],u-u%4)
        d = c['devices']['orbbec_head']
        d['depth']['latency_s'] = .07
        d['rgb'].update(fps=15,time_offset_s=.004)
        c['devices']['kinect_top']['enabled'] = False
        s,t,u = schedule(c,'native',1440,5230,[1812,2780])
        self.assertEqual(len(s),2)
        self.assertLess(len(s['orbbec_head_rgb']['tick']),len(s['orbbec_head_depth']['tick']))
        with TemporaryDirectory() as td:
            dest = Path(td)
            out = timeline(dest,s,t,u,120)
            self.assertGreater(out['orbbec_head_depth']['missing_at_control'],0)
            self.assertGreater(out['orbbec_head_depth']['max_age_s'],.07)
        s,t,u = schedule(c,'control',1440,1440)
        np.testing.assert_array_equal(t,[1440])
        self.assertEqual(len(u),1)

    def test_lenses(self):
        for device in self.cfg['devices'].values():
            pose(device['stereo']['T_rgb_depth'])
            pose(device['mount']['T_parent_rgb'])
            for op in [device['depth'],device['rgb']]:
                for kind,k in [('none',[]),('brown_conrady',[.003,-.001,.0002,.003,-.0003]),
                            ('rational',[.01,.02,.002,.0002,.0003,.005,-.001,.0001])]:
                    op['distortion'] = dict(model=kind,coefficients=k)
                    y,x = np.mgrid[0:op['height']:43,0:op['width']:39]
                    u,v = rays(x,y,op)
                    uv = pixels(np.stack([u,v,np.ones_like(u)],-1),op)
                    np.testing.assert_allclose(uv,np.stack([x,y],-1),atol=1.e-6)

    def test_metric_registration(self):
        device = self.cfg['devices']['orbbec_head']
        device['stereo']['T_rgb_depth'] = np.eye(4)
        d = device['depth']
        d.update(width=5,height=4,fx=1,fy=1,cx=0,cy=0)
        device['rgb'].update(width=3,height=3,fx=.25,fy=.25,cx=0,cy=0)
        z = np.zeros((4,5),'u2')
        z[0,:2] = [850,650]
        z[-1,-1] = 1200
        image = register(z,device)
        self.assertEqual(np.isfinite(image).sum(),2)
        self.assertAlmostEqual(image[0,0],.65,6)
        self.assertAlmostEqual(image[1,1],1.2,6)
        self.assertTrue(np.isnan(image[2,2]))
        device['stereo']['T_rgb_depth'][0,3] = .36
        device['rgb']['fx'] = 1
        image = register(z,device)
        self.assertAlmostEqual(image[0,0],.85,6)
        self.assertAlmostEqual(image[0,2],.65,6)


if __name__=='__main__':
    unittest.main()

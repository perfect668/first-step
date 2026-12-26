"""Select contacts by actual closed pad geometry, independent of the planned material id."""
import numpy as np
from motion import CLOSED

PAD = np.array([.009, CLOSED/2, .012])
LINES = np.array([-.008,.008])


def boundary(mesh):
    return np.vstack([np.column_stack([mesh[e][:-1],mesh[e][1:]])
                      for e in ('near','far','head','foot')])


def unblocked(local,faces,samples):
    # Look back through the slot along -tool Z. The intended face has zero
    # distance at its own material sample. Any intervening sheet blocks it.
    a,b,c = local[faces].transpose(1,0,2)
    u,v = b-a,c-a
    det = u[:,0]*v[:,1]-u[:,1]*v[:,0]
    ok = np.abs(det)>1.e-13
    det = np.where(ok,det,1.)
    for p in samples:
        r = p-a
        alpha = (r[:,0]*v[:,1]-r[:,1]*v[:,0])/det
        beta = (u[:,0]*r[:,1]-u[:,1]*r[:,0])/det
        back = r[:,2]-alpha*u[:,2]-beta*v[:,2]
        inside = (alpha>=-1e-8)&(beta>=-1e-8)&(alpha+beta<=1+1e-8)
        if np.any(ok&inside&(back>1.e-6)&(back<.15)):
            return False
    return True


def capture(g,q,mesh):
    # A linear FE edge is fixed by two distinct material samples. Only accept
    # a segment if BOTH samples are strictly inside the 18 x 4 x 12 mm pad gap.
    assert abs(g.width-CLOSED)<1.e-9 and not len(g.ids)
    v = (q-g.T[:3,3])@g.T[:3,:3]
    ids = boundary(mesh)
    a,b = v[ids].transpose(1,0,2)
    ok = (np.minimum(a[:,0],b[:,0])<=LINES[0])&(np.maximum(a[:,0],b[:,0])>=LINES[1])
    ids,a,b = ids[ok],a[ok],b[ok]
    alpha = (LINES[None,:]-a[:,0:1])/(b[:,0:1]-a[:,0:1])
    local = a[:,None]+alpha[:,:,None]*(b-a)[:,None]
    valid = ((np.abs(local)<=PAD).all(2)&(local[:,:,2]<=0)).all(1)
    if valid.sum()==1:
        i = np.nonzero(valid)[0][0]
        if not unblocked(v,mesh['faces'],local[i]):
            return dict(method='occluded')
        g.ids = ids[i].astype(np.int32)
        g.local = v[g.ids].copy()
        weights = np.column_stack([1-alpha[i],alpha[i]])
        assert np.linalg.matrix_rank(weights)==2
        np.testing.assert_allclose(weights@g.local,local[i],atol=1e-12)
        return dict(method='linear_edge',samples_m=local[i],weights=weights)
    if valid.sum()>1:
        return dict(method='ambiguous')
    g.close(q,dict(jaw_closed_m=CLOSED,box_half_extent_m=PAD))
    inside = g.local[:,2]<=0
    g.ids,g.local = g.ids[inside],g.local[inside]
    if len(g.ids)>1 or not unblocked(v,mesh['faces'],g.local):
        g.ids,g.local = g.ids[:0],g.local[:0]
        return dict(method='ambiguous')
    return dict(method='vertex' if len(g.ids) else 'empty',samples_m=g.local)

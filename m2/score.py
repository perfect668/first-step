"""Material-index scoring in the table plane. No simulation or controller dependencies."""
import numpy as np


def pairs(mirror):
    if len(mirror) != 484:
        raise ValueError("expected M1 topology")
    j, i = np.indices((22, 22))
    ids = (22*j+i)[i+j < 21]
    other = np.asarray(mirror)[ids]
    assert len(ids) == 231 and len(np.unique(np.r_[ids, other])) == 462
    np.testing.assert_array_equal(other, 22*(21-ids%22)+(21-ids//22))
    return ids, other


def measure(q, pair):
    """Return corner distance [cm] and mean squared horizontal mismatch [cm²]."""
    xy = np.asarray(q, dtype=np.float64)[..., :2]*100
    left, right = pair
    return (np.linalg.norm(xy[..., 0, :]-xy[..., 483, :], axis=-1),
            np.mean(np.sum((xy[..., left, :]-xy[..., right, :])**2, axis=-1), axis=-1))


def motion_window(q, v):
    """Use every physics sample over one continuous window, after withdrawal."""
    pts = q.astype(float)*1000
    extent = np.linalg.norm(np.ptp(pts, axis=0), axis=-1)
    ab = np.linalg.norm(pts[:, 0, :2]-pts[:, 483, :2], axis=-1)
    corners = np.linalg.norm(np.ptp(pts[:, [0,483], :2], axis=0), axis=-1)
    return dict(rms_extent_mm=float(np.sqrt(np.mean(extent**2))),
                max_extent_mm=float(extent.max()), corner_extent_mm=float(corners.max()),
                distance_range_mm=float(np.ptp(ab)),
                rms_speed_mm_s=float(np.sqrt(np.mean(np.sum(v.astype(float)**2, axis=-1)))*1000))


def settled(stats, thresholds):
    return all(stats[key] <= limit for key,limit in thresholds.items())


def self_test(rest, mirror):
    pair = pairs(mirror)
    flat = measure(rest, pair)
    # The ideal fixture is private to this test and never passed to an engine.
    ideal = rest.copy()
    ideal[pair[0], :2] = rest[pair[1], :2]
    ideal[pair[0], 2] += .002
    folded = measure(ideal, pair)
    np.testing.assert_allclose(flat, [42.4264, 344.2177], atol=.0001, rtol=0)
    np.testing.assert_allclose(folded, [0., 0.], atol=1.e-9, rtol=0)
    return dict(pairs=len(pair[0]), crease=22, units=["cm", "cm^2"],
                flat=list(map(float, flat)), ideal=list(map(float, folded)), passed=True)

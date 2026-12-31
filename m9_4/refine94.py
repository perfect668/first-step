"""One conforming local remesh of the original material rectangle, before release.

Both levels are part of ONE mesh variant. Keep original vertex IDs and attach
each new sample to a specific edge of the previous triangulation, with weight 1/2.
"""

import numpy as np


def remesh(base):
    assert len(base["rest"]) == 1891 and len(base["faces"]) == 3600
    xyz = list(base["rest"].astype(float))
    uv = list(base["uv"].copy())
    sides = {k: base[k].tolist() for k in ("near", "far", "head", "foot")}
    faces = base["faces"].tolist()
    parents = []
    levels = []

    def pair(i, j):
        return min(i, j), max(i, j)

    def red(t):
        x, y = np.mean([uv[j] for j in t], 0)
        return (x > (0.99 if level == 0 else 1.05) and y < (0.18 if level == 0 else 0.12)) or (
            x > (1.62 if level == 0 else 1.68) and y < (0.78 if level == 0 else 0.72)
        )

    for level in range(2):
        mid = {}
        for tri in faces:
            if red(tri):
                for i, j in zip(tri, tri[1:] + tri[:1]):
                    key = pair(i, j)
                    if key not in mid:
                        mid[key] = len(xyz)
                        xyz.append(0.5 * (xyz[i] + xyz[j]))
                        uv.append(0.5 * (uv[i] + uv[j]))
                        parents.append(key)
                        levels.append(level + 1)
        refined = []
        for a, b, c in faces:
            d, e, f = [mid.get(pair(i, j)) for i, j in [(a, b), (b, c), (c, a)]]
            n = sum(x is not None for x in (d, e, f))
            if n == 0:
                refined.append([a, b, c])
            elif n == 3:
                refined.extend([[a, d, f], [d, b, e], [f, e, c], [d, e, f]])
            else:
                while d is None or (n == 2 and e is None):
                    a, b, c = b, c, a
                    d, e, f = e, f, d
                if n == 1:
                    refined.extend([[a, d, c], [d, b, c]])
                else:
                    refined.extend([[d, b, e], [a, d, e], [a, e, c]])
        faces = refined
        for k, line in sides.items():
            edge = [line[0]]
            for a, b in zip(line, line[1:]):
                if pair(a, b) in mid:
                    edge.append(mid[pair(a, b)])
                edge.append(b)
            sides[k] = edge

    faces = np.asarray(faces, np.int32)
    uv = np.asarray(uv)
    xyz = np.asarray(xyz, "f")
    tri = uv[faces]
    x, y = (tri[:, 1:] - tri[:, :1]).transpose(1, 0, 2)
    area2 = x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]
    assert area2.min() > 0 and abs(area2.sum() * 0.5 - 1.62) < 1.0e-10
    edges = np.sort(np.column_stack((faces.ravel(), np.roll(faces, -1, 1).ravel())), 1)
    pairs, counts = np.unique(edges, axis=0, return_counts=True)
    assert np.all(counts <= 2) and len(xyz) - len(pairs) + len(faces) == 1
    rim = set(map(tuple, pairs[counts == 1]))
    assert rim == set(pair(a, b) for line in sides.values() for a, b in zip(line, line[1:]))
    return dict(
        rest=xyz,
        faces=faces,
        pinned=base["pinned"],
        uv=uv,
        mid_parents=np.asarray(parents, np.int32),
        level=np.asarray(levels, np.int8),
        **{k: np.asarray(v, np.int32) for k, v in sides.items()},
    )

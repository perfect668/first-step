"""Mechanical evidence. NumPy only, independent of EnJade, torch and the planner."""

import numpy as np
from core94 import local

CUTS = (-8.0, 0.0, 8.0)
DEEP_MM = 10.0


def profile():
    """Solid loft from AGX STL sections, in link coordinates. Millimetres.
    Columns are -link Y (depth), half width, inner Z and outer Z.
    The stock three broad URDF boxes would double the parallel pad length.
    """
    return np.array(
        [
            [0, 10, 0, 7],
            [5, 11.555, 0, 7.215],
            [10.02, 12.715, 0, 7.756],
            [12.576, 13.198, 0.227, 8.136],
            [20, 14.360, 0.887, 9.603],
            [30, 15.798, 1.776, 12.175],
            [34, 16.431, 2, 13.370],
            [44, 18.671, 2, 16.780],
            [56, 22.641, 2, 21.52],
            [68, 28, 2, 26.5],
            [71, 28, 2, 26.5],
            [71.5, 8.5, 4, 26.5],
            [76.5, 8.5, 4, 26.5],
        ],
        float,
    )


def actual(pose, com, rest):
    """xyz + wxyz (not xyzw). Keep the two distinct accepted tip/link frames."""
    t = np.tile(np.eye(4), (2, 1, 1))
    w, x, y, z = (pose[2:, 3:] / np.linalg.norm(pose[2:, 3:], axis=1)[:, None]).astype(float).T
    t[:, :3, :3] = np.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ],
        -1,
    ).reshape(2, 3, 3)
    t[:, :3, 3] = pose[2:, :3] - (t[:, :3, :3] @ com[:, :, None])[:, :, 0]
    # Fit the central triad to the two actual triads. Each tip is measured separately.
    rel = t[:, :3, :3] @ rest[:, :3, :3].transpose(0, 2, 1)
    u, _, v = np.linalg.svd(rel.sum(0))
    c = np.eye(4)
    c[:3, :3] = u @ v
    c[:3, 3] = t[:, :3, 3].mean(0)
    assert np.linalg.det(c[:3, :3]) > 0.9999
    gap = float((t[1, :3, 3] - t[0, :3, 3]) @ c[:3, 1]) * 1000
    return c, t, gap


def topo(f):
    """Opposite face lookup across *material* edges, including local subdivisions."""
    adj = {}
    for i, tri in enumerate(f.tolist()):
        for a, b in zip(tri, tri[1:] + tri[:1]):
            adj.setdefault((min(a, b), max(a, b)), []).append(i)
    assert all(len(pair) in (1, 2) for pair in adj.values())
    return adj


def axial_trace(points, q, fingers):
    # All segment endpoints AND every change of slope of both pad walls.
    # Link coordinates in mm are (width, -depth, outward). A valid
    # midsurface must lie inward of both solid inner surfaces.
    P = profile()
    world = np.stack(points)
    worst = -np.inf
    for finger in fingers:
        xyz = local(world, finger) * 1000.0
        d = -xyz[:, 1]
        if d.max() > P[-1, 0]:
            return "edge beyond physical tool"
        for k in range(len(xyz) - 1):
            a, b = xyz[k : k + 2]
            lo, hi = sorted((d[k], d[k + 1]))
            cut = P[(P[:, 0] > lo) & (P[:, 0] < hi), 0]
            w = np.r_[0.0, 1.0, (cut - d[k]) / (d[k + 1] - d[k]) if hi > lo else np.empty(0)]
            poly = a + w[:, None] * (b - a)
            dep = -poly[:, 1]
            if (np.abs(poly[:, 0]) > np.interp(dep, P[:, 0], P[:, 1]) + 1e-5).any():
                return "outside pad width"
            worst = max(worst, np.max(poly[:, 2] - np.interp(dep, P[:, 0], P[:, 2])))
    return "outside inner faces" if worst > 1.0e-5 else ""


def trace(x, a, b, v, q, uv, f, adj, fingers):
    """Half-open X cuts, hem to mouth. Never skip a fold or switch layers."""

    def crossing(pair):
        i, j = pair
        t = (x - v[i, 0]) / (v[j, 0] - v[i, 0])
        return t, v[i] + t * (v[j] - v[i]), q[i] + t * (q[j] - q[i]), uv[i] + t * (uv[j] - uv[i])

    t, start, pt, mat = crossing((a, b))
    item = dict(
        x_mm=x,
        edge=[int(a), int(b)],
        weight=float(t),
        uv_m=mat,
        xyz_mm=start,
        axial_mm=float(-start[2]),
        reason="",
        faces=[],
        yz_mm=[start[1:]],
    )

    def bad(reason):
        item["reason"] = reason
        return item

    if start[2] >= 0.0:
        return bad("hem outside entrance")
    steps = [pt]
    pair = min(a, b), max(a, b)
    prev = -1
    p = start
    for _ in range(len(f)):
        nxt = [j for j in adj[pair] if j != prev]
        if len(nxt) != 1:
            return bad("open section")
        (prev,) = nxt
        item["faces"].append(prev)
        tri = f[prev].tolist()
        choices = [
            (min(i, j), max(i, j))
            for i, j in zip(tri, tri[1:] + tri[:1])
            if (v[i, 0] < x) != (v[j, 0] < x) and (min(i, j), max(i, j)) != pair
        ]
        if len(choices) != 1:
            return bad("ambiguous section")
        (pair,) = choices
        _, e, end, mat = crossing(pair)
        if e[2] < p[2] - 1.0e-6:
            return bad("fold back inside jaws")
        if e[2] >= 0.0:
            z = -p[2] / (e[2] - p[2])
            steps.append(steps[-1] + z * (end - steps[-1]))
            item["yz_mm"].append((p + z * (e - p))[1:])
            item["reason"] = axial_trace(steps, q, fingers)
            return item
        steps.append(end)
        item["yz_mm"].append(e[1:])
        p = e
    return bad("section loop")


def sections(q, frame, fingers, mesh, adj, side, anchor):
    """Use the selected material side and neighbourhood, across multiple edge elements."""
    q = q.astype(float, copy=False)
    v = local(q, frame) * 1000.0
    uv, f = mesh["uv"], mesh["faces"]
    edge = mesh[side]
    a, b = edge[:-1], edge[1:]
    dist = np.minimum(
        np.linalg.norm(uv[a] - anchor, axis=1), np.linalg.norm(uv[b] - anchor, axis=1)
    )
    result = []
    for x in CUTS:
        ids = np.flatnonzero(((v[a, 0] < x) != (v[b, 0] < x)) & (dist < 0.055))
        trials = [trace(x, a[i], b[i], v, q, uv, f, adj, fingers) for i in ids]
        ok = [r for r in trials if not r["reason"]]
        if len(ok) == 1:
            result.append(ok[0])
        elif len(trials) == 1:
            result.append(trials[0])
        else:
            result.append(
                dict(
                    x_mm=x,
                    reason="ambiguous fold" if trials else "width not spanned",
                    candidates=trials,
                )
            )
    reason = next((r["reason"] for r in result if r["reason"]), "")
    if not reason:
        ix = [int(np.flatnonzero(edge == r["edge"][0])[0]) for r in result]
        # Adjacent free-boundary intervals must span both outer sections monotonically.
        delta = np.diff(v[edge[min(ix) : max(ix) + 2], 0])
        if not ((delta > 0).all() or (delta < 0).all()):
            reason = "non-monotone hem"
    depth = None if reason else min(r["axial_mm"] for r in result)
    return dict(depth_mm=depth, reason=reason, cuts=result)


def pad_forces(contact, mesh, q, frame, fingers, anchor, detail=False):
    """One-sided normal loads on the inner pad, positive outward out of the gap.

    Reconstruct the signed contact stencil. Require opposing actual normals,
    a physical inner-pad witness and cloth on the same local material patch.
    Pure finger-finger, unsupported sides, wrist and other folds are excluded.
    """
    ids, w = contact["ids"], contact["weights"].astype(float)
    lam, normal = contact["lam"].astype(float), contact["normals"].astype(float)
    offsets = mesh["offsets"]
    cloth = (ids >= 0) & (ids < offsets[0])
    fn = (lam * normal).sum(1)
    cw = np.abs(w) * cloth
    positive = (cw.sum(1) > 0.999) & (fn > 1.0e-6)
    reports = []
    for i, f in enumerate(fingers):
        pad = (ids >= offsets[2 + i]) & (ids < offsets[3 + i])
        sign = (w * pad).sum(1)
        facing = normal @ f[:3, 2] * np.sign(sign)
        sel = np.flatnonzero(positive & (np.abs(sign) > 0.999) & (facing > 0.75))
        base = dict(N=0.0, rows=0, tangential_N=0.0)
        if len(sel):
            coeff = cw[sel] / cw[sel].sum(1)[:, None]
            tri = np.where(cloth[sel], ids[sel], 0)
            xyz = np.einsum("ijk,ij->ik", q[tri], coeff)
            uv = np.einsum("ijk,ij->ik", mesh["uv"][tri], coeff)
            # Soft witness to rigid witness via the actual pad stencil.
            v = mesh["pad"]
            ij = np.where(pad[sel], ids[sel] - offsets[2 + i], 0)
            pw = np.abs(w[sel]) * pad[sel]
            link = np.einsum("ijk,ij->ik", v[ij], pw / pw.sum(1)[:, None]) * 1000
            info = profile()
            d = -link[:, 1]
            error = np.abs(link[:, 2] - np.interp(d, info[:, 0], info[:, 2]))
            inside = (error < 0.06) & (d >= -1.0e-4) & (d <= 34.0)
            patch = np.linalg.norm(uv - anchor, axis=1) <= 0.032
            ok = inside & patch
            take = sel[ok]
            loads = fn[take] * facing[take]
            shear = (
                (lam[take] - fn[take, None] * normal[take]) * np.sign(sign[take])[:, None]
            ).sum(0)
            base = dict(
                N=float(loads.sum()), rows=len(take), tangential_N=float(np.linalg.norm(shear))
            )
            if detail:
                base.update(
                    contact_index=take,
                    N_each=loads,
                    pad_link_mm=link[ok],
                    cloth_uv_m=uv[ok],
                    cloth_centered_mm=local(xyz[ok], frame) * 1000,
                )
        reports.append(base)
    return reports


def same_material(cuts, q, frame):
    """Barycentrics never change after the close. No nearest-point tracking."""
    pts = []
    for c in cuts:
        a, b = c["edge"]
        x = c["weight"]
        pts.append((1.0 - x) * q[a].astype(float) + x * q[b].astype(float))
    world = np.stack(pts)
    return world, 1000 * local(world, frame)

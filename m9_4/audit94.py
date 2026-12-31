"""Full-rate CAD review independent of planning and task scores."""

import argparse
import numpy as np
from core94 import Z, read, dump
from metrology94 import actual
from motion import Kinematics
from ik94 import Audit, forward, err
from agx94 import FORCE, FINGERS, Geometry


def collisions(out, d, mesh, k, audit):
    j, frames = d["j"], d["tick"]
    # Check the actual accepted link frames against the entire H1 and bed
    # CAD. In particular, neither finger is exempted from rigid collision.
    values, labels = [], audit.labels
    for i in range(0, len(j), 128):
        sl = slice(i, i + 128)
        pose = np.stack([actual(p, mesh["com"], mesh["rest_link"])[1] for p in d["pose"][sl]])
        values.append(audit.hits(j[sl], 0.0, d["q"][sl], mesh["faces"], pose))
    hit = np.concatenate(values)
    np.savez_compressed(out / "audit.npz", tick=frames, pair=labels, hit=hit)
    problems = []
    for col in np.flatnonzero(np.any(hit >= 0, axis=0)):
        a, b = labels[col]
        ix = np.flatnonzero(hit[:, col] >= 0)
        kind = (
            ("pad_shell" if a in FINGERS else "arm_shell")
            if b == "shell"
            else ("robot" if b in audit.obj.links else ("manikin" if b == "manikin" else "bed"))
        )
        problems.append(
            dict(
                link=a,
                other=b,
                kind=kind,
                start=frames[ix[0]],
                end=frames[ix[-1]],
                ticks=len(ix),
                phase=sorted(set(d["phase"][ix])),
            )
        )
    return problems


def run(out):
    d = dict(np.load(out / "raw.npz"))
    mesh = dict(np.load(out / "mesh.npz"))
    hz = int(mesh["hz"])
    cfg = read(out / "config.json")
    k = Kinematics(cfg)
    J = d["j"]
    assert np.all(np.diff(d["tick"]) == 1)
    P = forward(k, J, np.zeros(len(J)))
    T = P[k.r.flange] @ k.r.tool
    np.testing.assert_allclose(T, d["tip"], atol=1.0e-8)
    mm, deg = err(T, d["goal"])
    margin = np.minimum(J - k.lo, k.hi - J)
    speed = np.abs(np.diff(J, axis=0)) * hz
    g = Geometry(k)
    actual_bodies = np.stack([g.actual(p) for p in d["pose"]])
    palm_mm, palm_deg = err(actual_bodies[:, 1], T)
    delta = d["joint"][:, :, 0].astype(float)
    mounts = T[:, None] @ mesh["rest_link"][None, :]
    mounts[:, :, :3, 3] += delta[:, :, None] * mounts[:, :, :3, 2]
    fit_mm, fit_deg = err(mounts.reshape(-1, 4, 4), actual_bodies[:, 2:].reshape(-1, 4, 4))
    command = d["closed"]
    assert np.isin(command, [0, 1]).all()
    assert np.all(d["drive"][command == 1] == -FORCE)
    assert np.array_equal(d["control"][:, :, 2], d["drive"])
    motors = np.max(np.abs(d["drive"]), axis=0)
    assert (motors <= g.effort).all()
    checker = Audit(cfg, k)
    problems = collisions(out, d, mesh, k, checker)
    checker.close()
    speed_ratio = np.max(speed / k.speed, axis=0, initial=0)
    slides = np.abs(np.diff(delta, axis=0)) * hz
    valid = bool(
        (margin >= 0.0).all()
        and (speed_ratio <= 1.0).all()
        and (delta >= k.slider[:, 0]).all()
        and (delta <= k.slider[:, 1]).all()
        and (slides <= k.slider[:, 2]).all()
        and mm.max() <= 0.55
        and deg.max() <= 0.26
        and all(p["kind"] in ("pad_shell", "arm_shell") for p in problems)
    )
    report = dict(
        frames=len(J),
        hz=hz,
        names=k.names,
        task_mm=mm.max(),
        task_deg=deg.max(),
        speed_ratio=speed_ratio,
        margin_rad=margin.min(0),
        min_slider_mm=1000 * delta.min(0),
        max_slider_mm=1000 * delta.max(0),
        slide_speed_m_s=slides.max(0, initial=0),
        drive_peak_N=motors,
        palm_max_mm=palm_mm.max(),
        palm_max_deg=palm_deg.max(),
        joint_fit_mm=fit_mm.max(),
        joint_fit_deg=fit_deg.max(),
        rigid_and_limits=valid,
        intersections=problems,
    )
    dump(out / "audit.json", report)
    print(out.name, "rigid_and_limits", valid, "issues", problems)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", nargs="+")
    for tag in p.parse_args().tag:
        run(Z / tag)

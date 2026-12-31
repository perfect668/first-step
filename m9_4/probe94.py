"""Check free drivers on the unmodified bed during a fresh natural drop."""

import argparse
import time
from core94 import Z, initial, dump, FORMAL
from agx94 import Rig, RELAXED
import numpy as np


def test(tag):
    out = Z / tag
    out.mkdir()
    for case in FORMAL:
        print("rest", initial(case)[0])
    rec, cfg, mesh = initial("tr00")
    print("create", rec)
    e = Rig(cfg, mesh)
    print("built", e.offsets, e.feedback)
    logs = []
    for i in range(1440):
        # A small arm excursion in free space, return exactly to park.
        t = min(1.0, (i + 1) / 240)
        j = e.k.park.copy()
        j[-1] += 0.09 * np.sin(np.pi * t) ** 2
        closed = int(60 <= i < 150)
        tip = e.k.fk(j, 2 * RELAXED).tip
        poses = e.step(tip, closed)
        if i in (0, 1, 4, 30, 60, 120, 180, 239, 480, 1439):
            s = e.w.contact_snapshot()
            print(
                e.tick,
                round(time.monotonic() - e.time, 3),
                np.round(1000 * e.position, 4),
                "mm",
                np.round(e.drive, 3),
                "N",
                len(s["ids"]),
                "rows",
                round(abs(poses[1] - tip).max(), 7),
                np.round(e.q().min(0), 3),
            )
            np.savez_compressed(out / f"c{e.tick}.npz", **s)
        logs.append((e.tick, tip, closed, e.body, e.feedback, e.drive, e.control))
    np.savez_compressed(
        out / "probe.npz",
        **dict(
            zip(
                ["tick", "tip", "closed", "pose", "state", "drive", "control"],
                map(np.array, zip(*logs)),
            )
        ),
        q=e.q(),
        **mesh,
    )
    dump(
        out / "setup.json",
        dict(scene=rec, settings=cfg, offsets=e.offsets, time=time.monotonic() - e.time),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("tag")
    test(a.parse_args().tag)

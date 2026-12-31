"""Separate cloth diagnostics from contact, rigid safety and coverage scoring."""

from pathlib import Path
import argparse
import os
import numpy as np
from core94 import Z, read, dump
from deformation import depth
from score import Rays, regions


def strain(out, d, m, metrics):
    f = m["faces"]
    ab = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)

    def length(q):
        return np.linalg.norm(q[:, ab[:, 0]] - q[:, ab[:, 1]], axis=2)

    base = length(m["rest"][None])[0]
    peak, edge, p99, velocity = [], [], [], []
    q = d["q"]
    for start in range(0, len(q), 64):
        a = length(q[start : start + 64]) / base
        peak.extend(a.max(1))
        edge.extend(a.argmax(1))
        p99.extend(np.percentile(a, 99, axis=1))
        x = q[start : start + 64]
        velocity.extend(
            np.max(
                np.linalg.norm(np.diff(x, axis=0, prepend=q[[max(0, start - 1)]]), axis=2), axis=1
            )
        )
    tick = d["tick"]
    np.savez_compressed(
        out / "strain.npz",
        tick=tick,
        ratio=peak,
        edge=ab[edge],
        p99=p99,
        max_node_motion_m=velocity,
    )
    bands = []
    for entry in metrics["grips"]:
        begin = entry["checkpoints"]["close"]["tick"]
        end = entry["open_command"] - 1
        active = (tick >= begin) & (tick <= end)
        j = np.argmax(np.where(active, peak, -np.inf))
        bands.append(
            dict(
                begin=begin,
                end=end,
                max_ratio=peak[j],
                tick=tick[j],
                edge=ab[edge[j]],
                max_p99_ratio=max(np.array(p99)[active]),
                max_step_mm=1000 * np.max(np.array(velocity)[active]),
            )
        )
    return dict(
        grip_intervals=bands,
        whole_max_ratio=max(peak),
        whole_max_p99=max(p99),
        max_step_mm=1000 * max(velocity),
    )


def review(out):
    metrics = read(out / "metrics.json")
    d = dict(np.load(out / "raw.npz"))
    m = dict(np.load(out / "mesh.npz"))
    c = read(out / "config.json")
    root = Path(os.environ["M5_LIB"])
    roi = regions(c)
    # The overhead camera displays these unmodified M5 masks.
    rays = Rays(root / "vertical.so")
    calf, dist = rays.project(d["q"], m["faces"], roi["right_calf"], True)
    face, _ = rays.project(d["q"], m["faces"], roi["face"])
    np.savez_compressed(
        out / "rays.npz",
        tick=d["tick"],
        count=calf,
        face=face,
        xy=roi["right_calf"].xy,
        mask=np.packbits(np.isfinite(dist), axis=1),
    )
    for name, t in metrics["coverage"].items():
        j = np.flatnonzero(d["phase"] == name)[-1]
        assert calf[j] == t["right_calf"]["covered"] and face[j] == t["face"]["covered"]
    del dist
    support = depth(out, root / "depth.so")
    info = dict(
        face_peak=int(face.max()),
        face_ticks=int((face > 0).sum()),
        support=support,
        strain=strain(out, d, m, metrics),
        withdrawal={},
    )
    for state in ("S1", "S2"):
        where = d["phase"] == state
        if not where.any():
            continue
        last = d["q"][where][-120:]
        speed = np.linalg.norm(np.diff(last, axis=0), axis=2) * int(m["hz"])
        info["withdrawal"][state] = dict(
            window_steps=len(last),
            mean_mm_per_s=1000 * speed.mean(),
            peak_mm_per_s=1000 * speed.max(),
        )
    print(out.name, "strain", info["strain"], "face", info["face_ticks"], flush=True)
    dump(out / "diagnostics.json", info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="+")
    for case in p.parse_args().tags:
        review(Z / case)

"""Consecutive physical clock and sparse contact witnesses. No restart from a movie."""

import time
import numpy as np
from core94 import initial, Z, dump, OBS, WAIT_SECONDS
from agx94 import Rig, pad_mesh
from ik94 import IK, Audit
from path94 import Path


def selected(w, offsets, full=False):
    snap = w.contact_snapshot(forces_only=not full)
    use = np.any(snap["ids"] >= offsets[1], axis=1)
    fields = ["ids", "weights", "lam", "normals"]
    if full:
        fields.extend(["position", "slip", "params"])
    return {x: snap[x][use] for x in fields}


class Run:
    def __init__(self, tag, case, refine=False):
        self.out = Z / tag
        self.out.mkdir(parents=True, exist_ok=False)
        self.case, self.c, self.m = initial(case)
        if refine:
            from refine94 import remesh

            self.m = remesh(self.m)
            self.c["blanket"]["cache_capacity"] *= 4
            self.c["blanket"]["contact"]["capacity"] *= 2
            print("local refinement", len(self.m["rest"]), len(self.m["faces"]))
        dump(self.out / "config.json", self.c)
        dump(self.out / "scene.json", self.case)
        self.rig = e = Rig(self.c, self.m)
        self.ik = IK(e.k)
        self.audit = Audit(self.c, e.k)
        self.j = e.k.park.copy()
        self.closed = 0
        self.frames, self.interactions = [], []
        self.drop = [(0, self.m["rest"].copy())]
        self.hz = e.hz
        self.events = []
        self.start = time.monotonic()
        np.savez_compressed(
            self.out / "mesh.npz",
            **self.m,
            com=e.geo.com,
            offsets=e.offsets,
            rest_link=e.geo.rest,
            pad=pad_mesh()[0],
            hz=e.hz,
        )

    def path(self):
        return Path(self.ik, self.hz, self.j, self.closed)

    def play(self, *paths):
        for path in paths:
            np.testing.assert_allclose(path.start, self.j, atol=1e-9)
            for seg in path.parts:
                self.segment(seg)

    def segment(self, seg):
        phase = seg.phase
        e = self.rig
        start = e.tick
        watch = phase not in ("S0", "S1", "S2")
        peak = np.zeros(2)
        for j, binary, t, g in zip(seg.j, seg.closed, seg.tip, seg.goal, strict=True):
            e.step(t, binary)
            self.j, self.closed = j.copy(), int(binary)
            coords = e.w.positions()
            if not np.isfinite(coords).all():
                raise RuntimeError(("invalid coordinates", e.tick))
            self.q = coords[: e.n].copy()
            if watch:
                a = selected(e.w, e.offsets)
                ids = a["ids"]
                if len(ids):
                    self.interactions.append((np.full(len(ids), e.tick), *a.values()))
                    for i in range(2):
                        hit = np.any((ids >= e.offsets[2 + i]) & (ids < e.offsets[3 + i]), axis=1)
                        cloth = np.any((ids >= 0) & (ids < e.n), axis=1)
                        fn = np.sum(a["lam"] * a["normals"], axis=1).clip(min=0.0)
                        peak[i] = max(peak[i], fn[hit & cloth].sum())
            if phase == "S0" and e.tick % 6 == 0:
                self.drop.append((e.tick, self.q))
            if phase != "S0" or e.tick == WAIT_SECONDS * e.hz:
                self.frames.append(
                    (e.tick, phase, j, binary, t, g, e.body, e.feedback, e.control, e.drive, self.q)
                )
        event = dict(
            phase=phase,
            start=start + 1,
            tick=e.tick,
            max_speed_ratio=seg.ratio,
            mm=seg.mm.max(),
            deg=seg.deg.max(),
            closed=int(binary),
            slide_mm=e.position * 1000,
            drive_N=e.drive,
            peak_cloth_N=peak,
        )
        self.events.append(event)
        print(
            f"{e.tick:5d} {phase:16s} {time.monotonic() - self.start:6.2f}s",
            "slide",
            np.round(e.position * 1000, 3),
            "N",
            np.round(e.drive, 3),
            "peak",
            np.round(peak, 3),
            flush=True,
        )
        if watch:
            np.savez_compressed(
                self.out / f"contact-{e.tick}.npz", **selected(e.w, e.offsets, True)
            )

    def wait(self, name):
        p = self.path()
        p.still(name, WAIT_SECONDS)
        self.play(p)

    def save(self):
        e = self.rig
        np.savez_compressed(
            self.out / "drop.npz",
            tick=np.array([x[0] for x in self.drop]),
            q=np.stack([x[1] for x in self.drop]),
        )
        if self.frames:
            keys = "tick phase j closed tip goal pose joint control drive q".split()
            np.savez(
                self.out / "raw.npz",
                **dict(zip(keys, map(np.stack, zip(*self.frames)), strict=True)),
            )
        data = {}
        if self.interactions:
            data = dict(
                zip(
                    ("tick", "ids", "weights", "lam", "normals"),
                    map(np.concatenate, zip(*self.interactions)),
                    strict=True,
                )
            )
        np.savez_compressed(self.out / "interactions.npz", **data)
        dump(
            self.out / "steps.json",
            dict(
                scene=self.case,
                input=OBS,
                steps=e.tick,
                hz=self.hz,
                free_cloth=int((e.unbound[: e.n] & 1).sum()),
                events=self.events,
                checked_free_targets=e.tick,
                commands=[0, 1],
                clock_starts=1,
                wall=time.monotonic() - self.start,
            ),
        )
        self.audit.close()

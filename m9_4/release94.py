"""Inspect the first transport ending without changing any score or threshold.

The CSV shows confirmed sections only. The diagnostic column retains rejected
axial projections as text. They are never counted as valid penetration depth.
"""

import argparse
import csv
import numpy as np
from core94 import FORMAL, HERE, read, rows
from metrology94 import actual, sections, topo


def inspect(folder):
    with (folder / "grip.csv").open(encoding="utf8", newline="") as f:
        ledger = {int(x["tick"]): x for x in csv.DictReader(f) if x["grip"] == "1"}
    g = read(folder / "metrics.json")["grips"][0]
    a, b = g["checkpoints"]["close"]["tick"], g["open_command"]
    events = {e["phase"]: e["tick"] for e in read(folder / "steps.json")["events"]}
    mesh = dict(np.load(folder / "witness.npz", allow_pickle=False))
    adj = topo(mesh["faces"])
    with np.load(folder / "continuous.npz", allow_pickle=False) as z:
        keep = z["g0_material"]
        q = z["g0_q"]
        np.testing.assert_array_equal(z["g0_tick"], np.arange(a, b))
    with np.load(folder / "motion.npz", allow_pickle=False) as z:
        pose = z["pose"]
        origin = int(z["tick"][0])
    with np.load(folder / "timeline.npz", allow_pickle=False) as z:
        calf = z["calf"]
    missed = [
        t for t in range(a, b) if not ledger[t]["depth_mm"] or ledger[t]["two_pads"] != "True"
    ]
    times = [("turn", events["turn"])]
    if missed:
        times.extend([("last_before_loss", missed[0] - 1), ("first_loss", missed[0])])
    times.append(("before_open", b - 1))
    for name, t in times:
        r = ledger[t]
        assert a <= t < b and r["command"] == "1"
        cloth = np.full((len(mesh["uv"]), 3), np.nan, dtype=q.dtype)
        cloth[keep] = q[t - a]
        T, fingers, gap = actual(pose[t - origin], mesh["com"], mesh["rest_link"])
        d = sections(cloth, T, fingers, mesh, adj, g["side"], np.array(g["anchor"]))
        assert r["reason"] == d["reason"]
        assert abs(float(r["gap_mm"]) - gap) < 1.0e-5
        if d["depth_mm"] is None:
            assert not r["depth_mm"]
        else:
            assert abs(float(r["depth_mm"]) - d["depth_mm"]) < 1.0e-5
        values = {}
        rejected = []
        for key, c in zip(("minus8_mm", "center_mm", "plus8_mm"), d["cuts"], strict=True):
            values[key] = None if c["reason"] else c["axial_mm"]
            if c["reason"]:
                depths = [str(round(x["axial_mm"], 4)) for x in c.get("candidates", [c])]
                rejected.append(f"X={c['x_mm']:+g} {c['reason']} ({', '.join(depths)})")
        yield dict(
            case=folder.name,
            event=name,
            tick=t,
            ticks_to_release=b - t,
            **values,
            min_mm=d["depth_mm"],
            invalid_projections_mm=" | ".join(rejected),
            minus_N=r["minus_N"],
            plus_N=r["plus_N"],
            max_slip_mm=r["max_material_slip_mm"],
            calf_points=int(calf[t - origin]),
            calf_total=len(mesh["right_calf_xyz"]),
        )


def check(root, export=False):
    path = root / "first_release.csv"
    data = [row for tag in FORMAL for row in inspect(root / tag)]
    if export:
        rows(path, data)
    else:
        with path.open(newline="", encoding="utf8") as file:
            for actual_row, expected in zip(csv.DictReader(file), data, strict=True):
                assert set(actual_row) == set(expected)
                for key, value in expected.items():
                    if isinstance(value, float):
                        assert abs(float(actual_row[key]) - value) < 1e-5
                    else:
                        assert actual_row[key] == ("" if value is None else str(value))
    print(len(data), "first-release measurements checked")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", action="store_true", help="regenerate first_release.csv")
    if not __debug__:
        p.error("run without -O")
    check(HERE / "evidence", p.parse_args().export)

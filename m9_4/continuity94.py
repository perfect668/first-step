"""Lossless CPU recomputation from close to opening, at all 120 Hz ticks.

Only a local material neighbourhood is needed. Any cloth vertex which entered
a gripper contact stencil is also retained. Unstored coordinates are NaN.
"""

from pathlib import Path
import argparse
import csv
import numpy as np
from core94 import HERE, read
from metrology94 import actual, same_material, topo
from verify94 import frame_reading

FIELDS = ("ids", "weights", "lam", "normals")


def extract(folder):
    m = np.load(folder / "mesh.npz")
    d = np.load(folder / "raw.npz")
    log = read(folder / "metrics.json")
    uv = m["uv"]
    q = d["q"]
    out = {}
    inter = dict(np.load(folder / "interactions.npz"))
    if not inter:
        inter = dict(
            tick=np.empty(0, int),
            ids=np.empty((0, 4), int),
            weights=np.empty((0, 4)),
            lam=np.empty((0, 3)),
            normals=np.empty((0, 3)),
        )
    for j, grip in enumerate(log["grips"]):
        prefix = f"g{j}_"
        t0 = grip["checkpoints"]["close"]["tick"]
        end = grip["open_command"]
        assert end > t0
        slab = slice(t0 - d["tick"][0], end - d["tick"][0])
        raw = slice(*np.searchsorted(inter["tick"], [t0, end]))
        ix = inter["ids"][raw]
        hit = ix[(ix >= 0) & (ix < len(uv))]
        near = np.linalg.norm(uv - grip["anchor"], axis=1) <= 0.125
        near[hit] = True
        keep = np.flatnonzero(near)
        out[prefix + "material"] = keep
        out[prefix + "q"] = q[slab][:, keep]
        out[prefix + "tick"] = d["tick"][slab]
        out[prefix + "contact_tick"] = inter["tick"][raw]
        for key in FIELDS:
            out[prefix + key] = inter[key][raw]
    if out:
        np.savez_compressed(folder / "continuous.npz", **out)


def verify(folder):
    log = read(folder / "metrics.json")
    if not log["grips"]:
        print(folder.name, "no closure")
        return
    m = dict(np.load(folder / "witness.npz", allow_pickle=False))
    d = dict(np.load(folder / "motion.npz", allow_pickle=False))
    raw = dict(np.load(folder / "continuous.npz", allow_pickle=False))
    with (folder / "grip.csv").open(newline="") as file:
        tab = {int(x["tick"]): x for x in csv.DictReader(file)}
    adj = topo(m["faces"])
    assert np.isin(d["closed"], [0, 1]).all() and np.all(np.diff(d["tick"]) == 1)
    assert np.all(d["drive"][d["closed"] == 1] == -10.0)
    assert np.max(np.abs(d["drive"])) <= 10.0
    for j, grip in enumerate(log["grips"]):
        prefix = f"g{j}_"
        sub = {k[len(prefix) :]: v for k, v in raw.items() if k.startswith(prefix)}
        t0 = grip["checkpoints"]["close"]["tick"]
        stop = grip["open_command"]
        np.testing.assert_array_equal(sub["tick"], np.arange(t0, stop))
        assert stop - t0 == grip["stable_ticks"]
        i0 = t0 - int(d["tick"][0])
        assert (
            d["closed"][i0 : stop - int(d["tick"][0])].all()
            and not d["closed"][stop - int(d["tick"][0])]
        )
        first = np.searchsorted(sub["contact_tick"], np.arange(t0, stop + 1))
        ids = sub["material"]
        patch = sub["q"]
        q = np.full((1, len(m["uv"]), 3), np.nan, dtype=patch.dtype)
        base = None
        result, expected = [], []
        for n, tick in enumerate(sub["tick"]):
            i = i0 + n
            q[0, ids] = patch[n]
            all_data = dict(q=q, pose=d["pose"][i : i + 1], tick=[tick])
            contact = {k: sub[k][first[n] : first[n + 1]] for k in FIELDS}
            val = frame_reading(
                0, all_data, m, adj, grip["side"], np.array(grip["anchor"]), contact, False, base
            )
            if n == 0 and val["depth_mm"] is not None:
                T, _, _ = actual(all_data["pose"][0], m["com"], m["rest_link"])
                base = (val["cuts"], *same_material(val["cuts"], q[0], T))
                val["slip_mm"] = np.linalg.norm(
                    same_material(val["cuts"], q[0], T)[1] - base[2], axis=1
                )
            row = tab[int(tick)]
            assert row["reason"] == val["reason"], (folder, j, tick, row["reason"], val["reason"])
            assert val["pressure_both"] == (row["two_pads"] == "True")
            result.append(
                [
                    val["gap_mm"],
                    val["depth_mm"] if val["depth_mm"] is not None else np.nan,
                    *[p["N"] for p in val["pads"]],
                    max(val.get("slip_mm", [np.nan])),
                ]
            )
            expected.append(
                [
                    float(row[k]) if row[k] else np.nan
                    for k in ("gap_mm", "depth_mm", "minus_N", "plus_N", "max_material_slip_mm")
                ]
            )
        np.testing.assert_allclose(result, expected, rtol=1e-6, atol=2e-5, equal_nan=True)
        mat = np.array(result)
        loss = np.isnan(mat[:, 1])
        weak = (mat[:, 2:4] <= 0).any(1)
        assert loss.sum() == grip["missing_sections"] and weak.sum() == grip["missing_bilateral"]
        if not loss.all():
            np.testing.assert_allclose(np.nanmin(mat[:, 1]), grip["min_confirmed_mm"], atol=2.0e-5)
        print(
            folder.name,
            "grip",
            j + 1,
            len(mat),
            "ticks, unavailable cuts",
            int(loss.sum()),
            "missing two-pad load",
            int(weak.sum()),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="*")
    parser.add_argument(
        "--extract", action="store_true", help="create compact files from original traces"
    )
    args = parser.parse_args()
    folders = args.folders or sorted(p.parent for p in (HERE / "evidence").glob("*/witness.npz"))
    if not folders:
        parser.error("no cases")
    for folder in folders:
        if args.extract:
            extract(folder)
        verify(folder)

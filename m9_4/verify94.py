"""Independent CPU check for the compact M9.4 evidence. Requires only NumPy."""

from pathlib import Path
import argparse
import numpy as np
from core94 import HERE, read
from metrology94 import DEEP_MM, actual, topo, sections, pad_forces, same_material

SITES = ("right_calf", "other_calf", "right_thigh", "left_thigh", "trunk", "face")
PROTECTED = SITES[1:-1]


def project(q, f, xyz, pitch):
    """Double precision vertical intersections on the original sampled body surface."""
    xy = xyz[:, :2]
    origin = xy.min(0)
    ij = np.rint((xy - origin) / pitch).astype(int)
    np.testing.assert_allclose(ij * pitch + origin, xy, atol=1e-10, rtol=0.0)
    grid = np.full(tuple(1 + ij.max(0)), -1, np.int32)
    grid[tuple(ij.T)] = np.arange(len(xy))
    assert (grid >= 0).sum() == len(xy)
    tri = q[f].astype(float)
    low = np.floor((tri[:, :, :2].min(1) - origin) / pitch).astype(int)
    high = np.ceil((tri[:, :, :2].max(1) - origin) / pitch).astype(int) + 1
    lo = low.clip(min=0)
    hi = np.minimum(high, grid.shape)
    mask = np.zeros(len(xy), bool)
    for k in np.flatnonzero((lo < hi).all(1)):
        a, b, c = tri[k]
        u, v = b - a, c - a
        det = u[0] * v[1] - u[1] * v[0]
        if abs(det) < 1.0e-13:
            continue
        x, y = lo[k]
        x1, y1 = hi[k]
        ids = grid[x:x1, y:y1]
        ids = ids[ids >= 0]
        d = xyz[ids] - a
        s = (d[:, 0] * v[1] - d[:, 1] * v[0]) / det
        t = (d[:, 1] * u[0] - d[:, 0] * u[1]) / det
        valid = (
            (s >= -1.0e-9)
            & (t >= -1.0e-9)
            & (s + t <= 1.0 + 1.0e-9)
            & (a[2] + s * u[2] + t * v[2] >= xyz[ids, 2])
        )
        mask[ids[valid]] = True
    return mask


def scores(masks, states):
    assert states[0] == "S0"
    result = {}
    for i, state in enumerate(states):
        table = {}
        for name in SITES:
            hit = masks[name]
            total = hit.shape[1]
            base = int(hit[0].sum())
            count = int(hit[i].sum())
            lost = int((hit[0] & ~hit[i]).sum())
            table[name] = dict(
                total=total,
                covered=count,
                fraction=count / total,
                baseline_covered=base,
                lost=lost,
                exposed=lost / base if base else None,
            )
        result[str(state)] = table
    return result


def passes(table):
    out = {}
    for name, row in table.items():
        calf = row["right_calf"]["fraction"]
        protected = [row[k]["exposed"] for k in PROTECTED]
        out[name] = bool(
            (calf <= 0.20 if name == "S1" else calf >= 0.90)
            and row["face"]["covered"] == 0
            and all(a is not None and a <= 0.10 for a in protected)
        )
    return out


def frame_reading(frame_id, raw, mesh, adj, side, anchor, contact, detail=False, baseline=None):
    q = raw["q"][frame_id]
    T, F, gap = actual(raw["pose"][frame_id], mesh["com"], mesh["rest_link"])
    measurement = sections(q, T, F, mesh, adj, side, anchor)
    pressure = pad_forces(contact, mesh, q, T, F, anchor, detail)
    out = dict(
        tick=int(raw["tick"][frame_id]),
        gap_mm=gap,
        **measurement,
        pads=pressure,
        pressure_both=all(p["N"] > 0 for p in pressure),
    )
    depth = measurement["depth_mm"]
    out["deep"] = depth is not None and depth >= DEEP_MM and out["pressure_both"]
    if baseline is not None:
        cuts, world0, local0 = baseline
        world1, local1 = same_material(cuts, q, T)
        out.update(
            world_delta_mm=1000 * (world1 - world0),
            material_delta_mm=local1 - local0,
            slip_mm=np.linalg.norm(local1 - local0, axis=1),
        )
    return out


def contacts(source, tick):
    ids = source["contact_tick"] == tick
    return {key: source["contact_" + key][ids] for key in ("ids", "weights", "lam", "normals")}


def verify(folder):
    expected = read(folder / "metrics.json")
    with np.load(folder / "witness.npz", allow_pickle=False) as saved:
        data = dict(saved)
    states = data["states"].tolist()
    if states:
        masks = {}
        for name in SITES:
            masks[name] = np.stack(
                [
                    project(q, data["faces"], data[name + "_xyz"], data["pitch"])
                    for q in data["states_q"]
                ]
            )
            np.testing.assert_array_equal(masks[name], data[name + "_mask"])
        table = scores(masks, states)
        assert table == expected["coverage"] and passes(table) == expected["passes"]
        print(
            folder.name,
            "right calf",
            {s: round(100 * r["right_calf"]["fraction"], 3) for s, r in table.items()},
        )
    adj = topo(data["faces"])
    seen = 0
    for j, grasp in enumerate(expected["grips"]):
        base = None
        for name, row in grasp["checkpoints"].items():
            (k,) = np.flatnonzero(data["tick"] == row["tick"])
            assert data["shot"][k] == name and data["grip"][k] == j
            closure = name == "close"
            c = contacts(data, row["tick"])
            val = frame_reading(
                k, data, data, adj, grasp["side"], np.array(grasp["anchor"]), c, True, base
            )
            for key in ("reason", "pressure_both", "deep"):
                assert val[key] == row[key], (folder, j, name, key)
            for key in ("depth_mm", "gap_mm", "material_delta_mm", "world_delta_mm", "slip_mm"):
                if val.get(key) is None:
                    assert row.get(key) is None
                else:
                    np.testing.assert_allclose(val[key], row[key], rtol=1.0e-6, atol=2.0e-5)
            for a, b in zip(val["cuts"], row["cuts"], strict=True):
                assert a["reason"] == b["reason"] and a.get("edge") == b.get("edge")
                if "axial_mm" in a:
                    np.testing.assert_allclose(a["axial_mm"], b["axial_mm"], atol=2.0e-5)
            for a, b in zip(val["pads"], row["pads"], strict=True):
                assert a["rows"] == b["rows"]
                np.testing.assert_allclose(a["N"], b["N"], atol=1.0e-5)
            if closure and val["depth_mm"] is not None:
                T, _, _ = actual(data["pose"][k], data["com"], data["rest_link"])
                base = (val["cuts"], *same_material(val["cuts"], data["q"][k], T))
            if name in ("close", "proof", "before_open"):
                print(
                    "  grip",
                    j + 1,
                    name,
                    "mm",
                    np.round(val["depth_mm"], 2) if val["depth_mm"] is not None else val["reason"],
                    "N",
                    np.round([p["N"] for p in val["pads"]], 3),
                )
            seen += 1
    assert len(data["tick"]) == seen
    print(folder.name, len(states), "states,", seen, "actual-pose frames verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="*")
    args = parser.parse_args()
    folders = args.folders or sorted(p.parent for p in (HERE / "evidence").glob("*/witness.npz"))
    if not folders:
        parser.error("no evidence")
    for path in folders:
        verify(path)

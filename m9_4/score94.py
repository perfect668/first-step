"""Export unmodified states, pressure stencils and continuous grip diagnostics."""

import argparse
import os
from pathlib import Path
import numpy as np
from core94 import Z, WAIT_SECONDS, read, dump, rows
from metrology94 import actual, topo, same_material
from verify94 import SITES, scores, passes, frame_reading
from score import regions, Rays


def pressure_at(source, tick):
    a, b = np.searchsorted(source["tick"], [tick, tick + 1])
    return {k: v[a:b] for k, v in source.items() if k != "tick"}


def count_surface(folder, d, m, cfg, witness):
    rays = Rays(Path(os.environ["M5_LIB"]) / "vertical.so")
    state, ids = [], []
    for name in ("S0", "S1", "S2"):
        ix = np.flatnonzero(d["phase"] == name)
        if not len(ix):
            continue
        (event,) = [r for r in read(folder / "steps.json")["events"] if r["phase"] == name]
        assert event["tick"] == d["tick"][ix[-1]]
        assert event["tick"] - event["start"] + 1 == WAIT_SECONDS * int(m["hz"])
        state.append(name)
        ids.append(ix[-1])
    obs = d["q"][ids]
    witness.update(
        states=np.array(state),
        states_tick=d["tick"][ids],
        states_q=obs,
        pitch=cfg["target"]["pitch_m"],
    )
    mask = {}
    roi = regions(cfg)
    assert tuple(roi) == SITES
    for key, r in roi.items():
        count, dist = rays.project(obs, m["faces"], r, True)
        mask[key] = np.isfinite(dist)
        np.testing.assert_array_equal(count, mask[key].sum(1))
        witness[key + "_xyz"] = np.column_stack((r.xy, r.z))
        witness[key + "_mask"] = mask[key]
    return scores(mask, state)


def longest(flags):
    y = np.diff(np.r_[0, np.asarray(flags, int), 0])
    return int(np.max(np.flatnonzero(y == -1) - np.flatnonzero(y == 1), initial=0))


def grip_report(g, items, log, d, m, adj, touch, selection, total):
    start, end = items
    side, anchor = selection["side"], np.array(selection["anchor"])

    def event(name):
        idx = np.flatnonzero((d["phase"] == ("re_" if g else "") + name))
        if len(idx):
            return int(idx[-1])
        raise ValueError((g, name))

    closed = event("close")
    release = end + 1 < len(d["tick"]) and not d["closed"][end + 1]
    stop = event("open") if release else end
    assert start <= closed <= end
    keys = {name: event(name) for name in ("close", "press", "lift", "proof")}
    keys.update(midway=(keys["proof"] + end) // 2, before_open=end)
    if release:
        # The open command may start in flight. The early contact can decay
        # through the open segment. Test separation once the tool has withdrawn.
        withdrawn = next(
            (i - 1 for i in range(stop + 1, len(d["tick"])) if d["phase"][i] in ("S1", "S2")),
            len(d["tick"]) - 1,
        )
        keys.update(open=stop, withdrawn=withdrawn)
    checkpoints, base = {}, None
    for key, idx in keys.items():
        tick = d["tick"][idx]
        data = pressure_at(touch, tick)
        info = frame_reading(idx, d, m, adj, side, anchor, data, True, base)
        checkpoints[key] = info
        total.append((idx, g, key))
        if key == "close" and info["depth_mm"] is not None:
            T, _, _ = actual(d["pose"][idx], m["com"], m["rest_link"])
            base = (info["cuts"], *same_material(info["cuts"], d["q"][idx], T))
    for i in range(start, (keys.get("withdrawn", end) + 1)):
        tick = d["tick"][i]
        contact = pressure_at(touch, tick)
        a = frame_reading(i, d, m, adj, side, anchor, contact, False, base)
        left_pad, r = a["pads"]
        slip = np.max(a["slip_mm"]) if "slip_mm" in a else None
        log.append(
            dict(
                grip=g + 1,
                tick=tick,
                phase=d["phase"][i],
                command=d["closed"][i],
                gap_mm=a["gap_mm"],
                depth_mm=a["depth_mm"],
                reason=a["reason"],
                minus_N=left_pad["N"],
                plus_N=r["N"],
                two_pads=a["pressure_both"],
                max_material_slip_mm=slip,
            )
        )
    band = [p for p in log if d["tick"][closed] <= p["tick"] <= d["tick"][end]]
    assert len(band) == end - closed + 1
    missing = [x["depth_mm"] is None for x in band]
    weak = [not x["two_pads"] for x in band]
    depth = [x["depth_mm"] for x in band if x["depth_mm"] is not None]
    sample = [checkpoints[name] for name in ("lift", "proof", "midway", "before_open")]
    carried = bool(
        all(x["depth_mm"] is not None and x["pressure_both"] for x in sample)
        and not any(missing)
        and not any(weak)
    )
    deep = bool(checkpoints["close"]["deep"] and checkpoints["press"]["deep"])
    separated = (
        release
        and not any(p["N"] for p in checkpoints["withdrawn"]["pads"])
        and checkpoints["withdrawn"]["depth_mm"] is None
    )
    if base is not None:
        dz = np.mean(checkpoints["proof"]["world_delta_mm"], axis=0)[2]
        delta = np.mean(checkpoints["before_open"]["world_delta_mm"], axis=0)
        shift = np.linalg.norm(
            delta[:2] - np.mean(checkpoints["proof"]["world_delta_mm"], axis=0)[:2]
        )
        carried = bool(carried and dz > 0.0 and shift > 0.0)
    else:
        dz = shift = None
        carried = False
    return dict(
        side=side,
        anchor=anchor,
        command_start=d["tick"][start],
        open_command=d["tick"][end + 1] if release else None,
        stable_ticks=len(band),
        missing_sections=int(sum(missing)),
        missing_bilateral=int(sum(weak)),
        longest_section_loss=longest(missing),
        longest_pressure_loss=longest(weak),
        min_confirmed_mm=min(depth) if depth else None,
        min_loads_N=[min(p[k] for p in band) for k in ("minus_N", "plus_N")],
        deep=deep,
        carried=carried,
        tool_opened_and_clear=bool(separated),
        released_with_load=bool(carried and separated),
        material_lift_mm=dz,
        material_transport_xy_mm=shift,
        checkpoints=checkpoints,
    )


def measure(folder, selections=None):
    cfg = read(folder / "config.json")
    d = dict(np.load(folder / "raw.npz"))
    m = dict(np.load(folder / "mesh.npz"))
    n = len(d["tick"])
    assert (np.diff(d["tick"]) == 1).all() and (np.isin(d["closed"], [0, 1])).all()
    witness = {
        k: m[k]
        for k in (
            "faces",
            "uv",
            "near",
            "foot",
            "head",
            "far",
            "com",
            "rest_link",
            "offsets",
            "pad",
            "hz",
        )
        if k in m
    }
    table = count_surface(folder, d, m, cfg, witness)
    valid = passes(table)
    touch = dict(np.load(folder / "interactions.npz"))
    if not touch:
        touch = dict(
            tick=np.empty(0, int),
            ids=np.empty((0, 4), int),
            weights=np.empty((0, 4)),
            lam=np.empty((0, 3)),
            normals=np.empty((0, 3)),
        )
    assert np.all(np.diff(touch["tick"]) >= 0)
    adj = topo(m["faces"])
    edges = np.diff(np.r_[0, d["closed"].astype(int), 0])
    pairs = list(zip(np.flatnonzero(edges > 0), np.flatnonzero(edges < 0) - 1, strict=True))
    if selections is None:
        selections = read(folder / "plan.json")["selected"]
    assert len(selections) == len(pairs)
    log, take = [], []
    grips = [
        grip_report(j, pair, log, d, m, adj, touch, selections[j], take)
        for j, pair in enumerate(pairs)
    ]
    ids = np.array([k[0] for k in take], int)
    witness.update(grip=np.array([k[1] for k in take]), shot=np.array([k[2] for k in take]))
    witness.update({k: d[k][ids] for k in ("tick", "q", "pose", "closed", "drive", "joint", "j")})
    keep = np.isin(touch["tick"], witness["tick"])
    witness.update({"contact_" + k: v[keep] for k, v in touch.items()})
    np.savez_compressed(folder / "witness.npz", **witness)
    if log:
        rows(folder / "grip.csv", log)
    ok = len(valid) == 3 and all(valid.values())
    record = dict(
        case=read(folder / "scene.json"),
        tag=folder.name,
        coverage=table,
        passes=valid,
        coverage_ok=ok,
        grips=grips,
        frames=n,
    )
    dump(folder / "metrics.json", record)
    print(
        folder.name,
        "right calf",
        [round(a["right_calf"]["fraction"] * 100, 2) for a in table.values()],
        valid,
    )
    for i, g in enumerate(grips):
        print(
            "grip",
            i + 1,
            "deep held clear",
            g["deep"],
            g["carried"],
            g["tool_opened_and_clear"],
            "missing",
            g["missing_sections"],
            g["missing_bilateral"],
            "lift",
            g["material_lift_mm"],
            "xy",
            g["material_transport_xy_mm"],
        )
        for key, a in g["checkpoints"].items():
            print(
                " ",
                key,
                a["reason"] or round(a["depth_mm"], 3),
                round(a["gap_mm"], 2),
                np.round([p["N"] for p in a["pads"]], 3),
            )
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag", nargs="+")
    parser.add_argument("--dev-near", type=int)
    args = parser.parse_args()
    for name in args.tag:
        folder = Z / name
        selections = None
        if args.dev_near is not None:
            m = dict(np.load(folder / "mesh.npz"))
            idx = args.dev_near
            selections = [dict(side="near", anchor=m["uv"][m["near"][idx : idx + 2]].mean(0))]
        measure(folder, selections)

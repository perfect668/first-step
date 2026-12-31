"""Audit the source of the live observations, with no dependency on the simulator."""

from pathlib import Path
import argparse
import numpy as np
from core94 import Z, HERE, FORMAL, read, sha, dump, rows
from verify94 import project

PHASES = (
    "place",
    "open",
    "outside",
    "S1",
    "re_approach",
    "re_foot",
    "re_hold",
    "re_open",
    "re_park",
    "S2",
)


def extract(src, dst):
    tag = src.name
    assert tag in FORMAL
    dst.mkdir(parents=True, exist_ok=False)
    steps = read(src / "steps.json")
    d = np.load(src / "raw.npz")
    m = np.load(src / "mesh.npz")
    rays = np.load(src / "rays.npz")
    drop = np.load(src / "drop.npz")
    events = {v["phase"]: v["tick"] for v in steps["events"] if v["phase"] in PHASES}
    names = list(events)
    ix = np.array([events[k] - d["tick"][0] for k in names], dtype=int)
    init = drop["tick"] % steps["hz"] == 0
    np.savez_compressed(
        dst / "timeline.npz",
        ticks=d["tick"],
        calf=rays["count"],
        face=rays["face"],
        phase=np.array(names),
        markers=ix,
        q=d["q"][ix],
        drop_tick=drop["tick"][init],
        drop_q=drop["q"][init],
        rest=m["rest"],
    )
    root = src.parent
    rawlog = root / "logs" / (tag + ".log")
    (dst / "run.log").write_bytes(rawlog.read_bytes())
    meta = root / "validation"
    run = {k: (meta / (tag + "." + k)).read_text().strip() for k in ("start", "end", "rc")}
    run.update(
        case=tag,
        source=str(src),
        log_sha256=sha(rawlog),
        log_starts=sum(
            x.startswith("start " + tag + " " + tag + " ") for x in rawlog.read_text().splitlines()
        ),
        rule=sha(HERE / "rule94.json"),
        freeze=sha(HERE / "freeze.json"),
    )
    dump(dst / "run.json", run)


def verify(root):
    name = root.name
    clock = read(root / "run.json")
    assert clock["log_starts"] == 1 and clock["rc"] == "0" and clock["case"] == name
    assert sha(root / "run.log") == clock["log_sha256"]
    plan = read(root / "plan.json")
    assert clock["rule"] == plan["config_sha256"] and clock["freeze"] == plan["freeze_sha256"]
    t = dict(np.load(root / "timeline.npz", allow_pickle=False))
    w = dict(np.load(root / "witness.npz", allow_pickle=False))
    d = np.load(root / "motion.npz", allow_pickle=False)
    np.testing.assert_array_equal(t["ticks"], d["tick"])
    np.testing.assert_array_equal(t["drop_tick"], np.arange(0, 1441, 120))
    np.testing.assert_array_equal(t["drop_q"][0], t["rest"])
    np.testing.assert_array_equal(t["drop_q"][-1], w["states_q"][0])
    assert len(t["rest"]) == 1891 and len(w["faces"]) == 3600
    assert np.isfinite(t["drop_q"]).all() and np.isfinite(t["q"]).all()
    expected = read(root / "diagnostics.json")
    assert expected["face_ticks"] == int((t["face"] > 0).sum())
    by_phase = {}
    table = []
    for label, i, q in zip(t["phase"], t["markers"], t["q"], strict=True):
        assert label == d["phase"][i]
        by_phase[label] = q
        for k, region in (("calf", "right_calf"), ("face", "face")):
            hit = project(q, w["faces"], w[region + "_xyz"], w["pitch"])
            assert t[k][i] == int(hit.sum()), (name, label, region)
        table.append(
            dict(
                case=name,
                phase=str(label),
                tick=int(t["ticks"][i]),
                count=int(t["calf"][i]),
                total=len(w["right_calf_xyz"]),
                calf_pct=100 * int(t["calf"][i]) / len(w["right_calf_xyz"]),
                face=int(t["face"][i]),
            )
        )
    for k, q in zip(w["states"], w["states_q"], strict=True):
        if k != "S0":
            np.testing.assert_array_equal(q, by_phase[k])
    for item in plan["plans"]:
        first = item["stage"] == "first"
        q = w["states_q"][0] if first else by_phase["S1"]
        if first:
            np.testing.assert_array_equal(q[w["near"][46:50]], item["observed_m"])
        for b in item["options"]:
            idx = w[b["side"]][b["index"] : b["index"] + 2]
            midpoint = q[idx].astype(float).mean(0)
            np.testing.assert_allclose(midpoint, b["grasp"]["p"], atol=1.0e-8, rtol=0.0)
            np.testing.assert_allclose(w["uv"][idx].mean(0), b["anchor"], atol=1.0e-8)
        pre = item.get("pre_insert")
        if pre:
            key = item.get("choice", item.get("unexecuted_choice"))
            b = next(x for x in item["options"] if x["key"] == key)
            idx = w[b["side"]][b["index"] : b["index"] + 2]
            qt = by_phase["re_approach"][idx].astype(float).mean(0)
            np.testing.assert_allclose(qt, pre["new_p_m"], atol=1.0e-8)
            tick = next(x["tick"] for x in table if x["phase"] == "re_approach")
            assert tick == pre["tick"]
            if "choice" in item:
                target = plan["selected"][1]["grasp"]["p"]
                base = np.array(b["grasp"]["p"])
                np.testing.assert_allclose(
                    target, 0.5 * (base + qt) if pre["applied"] else base, atol=1e-8
                )
    print(name, "drop, observed stations and", len(table), "phase endpoints verified")
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--extract",
        type=Path,
        help="write extra data from the original result tree to a new folder",
    )
    p.add_argument("--export", action="store_true", help="rebuild phase_counts.csv")
    args = p.parse_args()
    if not __debug__:
        p.error("run without -O")
    base = HERE / "evidence"
    if args.extract:
        for tag in FORMAL:
            extract(Z / tag, args.extract / tag)
    else:
        counts = [row for tag in FORMAL for row in verify(base / tag)]
        if args.export:
            rows(base / "phase_counts.csv", counts)
        else:
            import csv

            with (base / "phase_counts.csv").open(encoding="utf8") as f:
                recorded = list(csv.DictReader(f))
            for a, b in zip(recorded, counts, strict=True):
                for k, value in b.items():
                    if isinstance(value, float):
                        assert abs(value - float(a[k])) < 1.0e-6
                    else:
                        assert a[k] == str(value)

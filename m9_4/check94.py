"""CPU-only end-to-end review of the published package. Python >=3.11 + NumPy."""

import argparse
import csv
from pathlib import Path
import numpy as np
from core94 import HERE, PROJECT, FORMAL, WAIT_SECONDS, OBS, read, sha
from verify94 import verify, passes
from continuity94 import verify as check_ticks


def check_clock(folder, d, steps):
    hz = steps["hz"]
    assert hz == 120 and steps["input"] == OBS and steps["free_cloth"] == 1891
    np.testing.assert_array_equal(d["tick"], np.arange(hz * WAIT_SECONDS, steps["steps"] + 1))
    assert set(d["closed"]).issubset({0, 1})
    assert np.all(d["drive"][d["closed"] == 1] == -10.0) and abs(d["drive"]).max() <= 10.0
    np.testing.assert_allclose(d["control"][:, :, 2], d["drive"], atol=1.0e-6)
    for key in ("pose", "j", "joint", "tip", "drive", "control"):
        assert np.isfinite(d[key]).all()
    end = 0
    obs = {}
    for e in steps["events"]:
        assert e["start"] == end + 1
        end = e["tick"]
        k = end - hz * WAIT_SECONDS
        assert d["phase"][k] == e["phase"] and d["closed"][k] == e["closed"]
        if e["phase"] in ("S0", "S1", "S2"):
            assert end - e["start"] + 1 == hz * WAIT_SECONDS and not e["closed"]
            obs[e["phase"]] = end
    assert end == steps["steps"]
    with np.load(folder / "witness.npz", allow_pickle=False) as w:
        assert dict(zip(w["states"], w["states_tick"], strict=True)) == obs
        ids = w["tick"] - d["tick"][0]
        for key in ("pose", "j", "joint", "closed", "drive"):
            np.testing.assert_array_equal(d[key][ids], w[key])
    return obs


def compare_ik(plan, obs):
    by_stage = {}
    for stage in plan["plans"]:
        role = stage["stage"]
        assert stage["observation_tick"] == obs["S0" if role == "first" else "S1"]
        rows = stage["ik"]
        assert [x["key"] for x in stage["options"]] == [x["candidate"] for x in rows]
        for x in rows:
            for key, mode in [("seven", 7), ("eleven", 11)]:
                trial = x[key]
                assert trial["candidate"] == x["candidate"] and trial["mode"] == mode
                assert 1 <= len(trial["tries"]) <= 5
                assert [a["seed"] for a in trial["tries"]] == list(range(len(trial["tries"])))
                if trial["ok"]:
                    assert trial["mm"] <= 0.55 and trial["deg"] <= 0.26
                    assert trial["speed_ratio"] <= 0.84 and trial["margin_rad"] >= 0.0
                else:
                    assert len(trial["tries"]) == 5 and trial["block"]["reason"]
        if rows:
            by_stage[role] = dict(
                candidates=len(rows),
                seven=sum(x["seven"]["ok"] for x in rows),
                eleven=sum(x["eleven"]["ok"] for x in rows),
                both=sum(x["seven"]["ok"] and x["eleven"]["ok"] for x in rows),
            )
        if "choice" in stage:
            assert any(x["ok"] and x["candidate"] == stage["choice"] for x in stage["chains"])
    assert [s["key"] for s in plan["selected"]] == [
        p["choice"] for p in plan["plans"] if "choice" in p
    ]
    return by_stage


def check_case(folder, full=True):
    for name, digest in read(folder / "raw_manifest.json")["sha256"].items():
        if (folder / name).exists():
            assert sha(folder / name) == digest, (folder, name)
    m = read(folder / "metrics.json")
    v = read(folder / "verdict.json")
    a = read(folder / "audit.json")
    diagnostics = read(folder / "diagnostics.json")
    steps = read(folder / "steps.json")
    scene = read(folder / "scene.json")
    assert v["tag"] == folder.name == m["tag"]
    assert m["case"] == v["scene"] == scene == steps["scene"]
    with np.load(folder / "motion.npz", allow_pickle=False) as saved:
        d = dict(saved)
    obs = check_clock(folder, d, steps)
    assert (
        m["coverage_ok"] == (len(obs) == 3 and all(passes(m["coverage"]).values())) == v["coverage"]
    )
    if folder.name in FORMAL:
        original = next(
            s for s in read(PROJECT / "m7/split.json")["scenes"] if s["id"] == folder.name
        )
        assert scene == original
        plan = read(folder / "plan.json")
        assert plan["case"] == folder.name and plan["input"] == OBS
        assert plan["config_sha256"] == sha(HERE / "rule94.json")
        assert plan["freeze_sha256"] == sha(HERE / "freeze.json")
        assert plan["rule"] == read(HERE / "rule94.json")
        assert steps["checked_free_targets"] == steps["steps"]
        assert compare_ik(plan, obs) == v["ik"]
    verify(folder)
    if full:
        check_ticks(folder)
    assert (
        len(m["grips"])
        == len(v["grips"])
        == int((np.diff(np.r_[0, d["closed"].astype(int)]) == 1).sum())
    )
    both = []
    for g, s in zip(m["grips"], v["grips"], strict=True):
        cp = g["checkpoints"]
        for item, ref in [
            ("close", "close_mm"),
            ("press", "hold_mm"),
            ("proof", "proof_mm"),
            ("before_open", "before_open_mm"),
        ]:
            assert s[ref] == cp[item]["depth_mm"]
        assert s["deep"] == g["deep"] == (cp["close"]["deep"] and cp["press"]["deep"])
        held = (
            not g["missing_sections"]
            and not g["missing_bilateral"]
            and (g["material_lift_mm"] or 0.0) > 0.0
            and (g["material_transport_xy_mm"] or 0.0) > 0.0
        )
        free = cp["withdrawn"]["depth_mm"] is None and not any(
            c["N"] for c in cp["withdrawn"]["pads"]
        )
        assert held == s["carried"] == g["carried"]
        assert free == s["clear"] == g["tool_opened_and_clear"]
        assert (held and free) == s["load_release"] == g["released_with_load"]
        both.append(g["deep"] and held and free)
    if v["flags"]:
        review = read(folder / "review.json") if (folder / "review.json").is_file() else {}
        assert v["valid"] == (a["rigid_and_limits"] and review.get("valid") is True)
    else:
        assert v["valid"] == a["rigid_and_limits"]
    parked = (
        "outside" in d["phase"]
        and "re_park" in d["phase"]
        and d["phase"][-1] == "S2"
        and np.max(abs(d["j"][-1] - d["j"][0])) < 1.0e-7
    )
    assert parked == v["withdrawal"]
    assert v["complete"] == bool(
        len(both) == 2
        and all(both)
        and v["coverage"]
        and parked
        and v["valid"]
        and not diagnostics["face_ticks"]
        and (not v["status"] or v["status"]["status"] == "completed")
    )
    print(folder.name, "verified", "complete", v["complete"], flush=True)
    return v


def media(folder, name, tag):
    with (folder / "media" / (name + ".csv")).open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert (folder / "media" / (name + ".mp4")).stat().st_size > 0
    d = np.load(folder / tag / "motion.npz", allow_pickle=False)
    ix = np.array([int(x["tick"]) for x in rows]) - d["tick"][0]
    assert ix[0] == 0 and ix[-1] == len(d["tick"]) - 1 and (np.diff(ix) > 0).all()
    np.testing.assert_array_equal(d["phase"][ix], [r["phase"] for r in rows])
    np.testing.assert_array_equal(np.arange(len(rows)), [int(r["frame"]) for r in rows])
    for g in read(folder / tag / "metrics.json")["grips"]:
        for key in ("close", "proof", "before_open"):
            assert g["checkpoints"][key]["tick"] in d["tick"][ix]
    print(name, tag, len(rows), "indexed frames", flush=True)


def check_bundle(folder, full):
    for name, expected in read(HERE / "freeze.json")["files"].items():
        assert sha(HERE / name) == expected, name
    manifest = read(folder / "inventory.json")
    files = {
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*")
        if p.is_file() and p != folder / "inventory.json" and not p.name.startswith(".")
    }
    assert set(manifest) == files, files.symmetric_difference(set(manifest))
    for name, digest in manifest.items():
        assert sha(folder / name) == digest, name
    print("verified hashes of", len(files), "evidence files", flush=True)
    for tag in ("f10", "r10b"):
        path = folder / "mesh_checks"
        assert sha(path / (tag + ".npz")) == read(path / (tag + ".json"))["inputs_sha256"]
    cases = {p.parent.name for p in folder.glob("*/witness.npz")}
    assert cases == set(FORMAL) | {"b10", "b11", "l01"}
    verdicts = {tag: check_case(folder / tag, full) for tag in sorted(cases)}
    assert verdicts["b10"]["grips"][0]["load_release"]
    assert not verdicts["b11"]["grips"][0]["deep"]
    assert verdicts["b11"]["endpoint_probe"]["peak_abs_z_mm"] < 1.0
    media(folder, "development", "l01")
    media(folder, "miss", "b11")
    media(folder, "normal", "b10")
    with np.load(folder / "probe.npz", allow_pickle=False) as probe:
        np.testing.assert_array_equal(probe["tick"], np.arange(1, 1441))
        assert np.all(probe["drive"][probe["closed"] == 1] == -10.0)
        assert np.max(abs(probe["drive"])) <= 10
        assert np.min(probe["state"][:, :, 0]) >= 0
        assert np.max(probe["state"][:, :, 0]) <= 0.05
        np.testing.assert_allclose(probe["pose"][:, 1, :3], probe["tip"][:, :3, 3], atol=1.0e-6)
    video = read(folder / "media/index.json")
    for key, case in video.items():
        if case in FORMAL:
            media(folder, key, case)
    print(
        "continuous validations",
        sum(verdicts[tag]["complete"] for tag in FORMAL),
        "of",
        len(FORMAL),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick", action="store_true", help="omit the per-tick contact/section recomputation"
    )
    parser.add_argument("--folder", type=Path, default=HERE / "evidence")
    args = parser.parse_args()
    if not __debug__:
        parser.error("assertions are required. Run without -O")
    check_bundle(args.folder, not args.quick)

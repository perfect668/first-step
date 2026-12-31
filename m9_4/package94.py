"""Check the frozen evaluations and the offline evidence package, with no GPU."""

import argparse
import csv
import tempfile
from pathlib import Path
from check94 import check_case, check_bundle, media
from core94 import HERE, PROJECT, FORMAL, read, sha
from history94 import verify as history
from release94 import check as inspect_release
from review94 import page

MEDIA = {
    "va03": "va03",
    "va00": "va00",
    "va01": "va01",
    "va02": "va02",
    "tx09": "train/tx09",
    "development": "l01",
    "normal": "b10",
    "miss": "b11",
}


def presentation(root):
    table = read(root / "media/index.json")
    assert list(table.items()) == list(MEDIA.items())
    old = read(PROJECT / "m4/evidence/assets.json")
    reported = read(root / "environment.json")["assets"]
    assert len(reported) == 131 and all(old[k] == v for k, v in reported.items())
    h1 = [k for k in reported if k.startswith("assets/h1/")]
    assert len(h1) == 106 and sum(k.endswith(".stl") for k in h1) == 104
    finish = read(PROJECT / "m7/config/cameras.json")["render"]["h1_finish"]
    assert finish["version"] == "white-arms-v2"
    assert min(finish["arm"]) >= 225 and max(finish["adapter"] + finish["gripper"]) <= 32
    for tag in FORMAL:
        a = read(root / tag / "appearance.json")
        record = read(root / tag / "raw_manifest.json")["sha256"]
        assert (
            a["tag"] == tag
            and a["motion"] == record["motion.npz"]
            and a["source"] == record["raw.npz"]
        )
        assert a["studio"] == sha(HERE / "studio94.py") and a["materials"] == finish
        assert a["asset_files"] == 106 and a["compared_meshes"] == 104 and len(a["links"]) == 24
        for side in ("L", "R"):
            for arm in ("base", *("link" + str(i) for i in range(1, 8))):
                assert a["links"]["AR5-5_07" + side + "_" + arm] == finish["arm"]
            for item in ("base", "link1", "link2"):
                assert a["links"][side + "_gripper_" + item] == finish["gripper"]
            assert a["links"][side + "_adapter"] == finish["adapter"]
        stages = {v["phase"]: v["tick"] for v in read(root / tag / "steps.json")["events"]}
        assert [r["phase"] for r in a["depth"]] == [
            "S0",
            "close",
            "proof",
            "place",
            "S1",
            "re_close",
            "re_proof",
            "re_hold",
            "S2",
        ]
        for row in a["depth"]:
            assert row["tick"] == stages[row["phase"]] and row["arm_samples"] > 0
            assert row["max_z_delta_m"] <= 1.0e-6
    n = 0
    for key, case in table.items():
        src = root / case
        video = root / "media" / (key + ".mp4")
        proof = read(video.with_suffix(".json"))
        assert proof["finish"] == finish and proof["tag"] == src.name
        assert proof["camera"]["eye"] == [2.85, 3.14, 3.52]
        assert proof["output"] == sha(video)
        assert proof["schedule"] == sha(video.with_suffix(".csv"))
        assert proof["renderer"] == sha(HERE / "studio94.py")
        raw = read(src / "raw_manifest.json")["sha256"]
        assert set(proof["source"]) == {
            "mesh.npz",
            "raw.npz",
            "motion.npz",
            "steps.json",
            "metrics.json",
            "verdict.json",
            "rays.npz",
        }
        assert all(raw[k] == v for k, v in proof["source"].items())
        with video.with_suffix(".csv").open(newline="", encoding="utf8") as f:
            assert len(list(csv.DictReader(f))) == proof["frames"]
        n += proof["frames"]
    print("H1", len(h1), "matched assets,", len(table), "movies,", n, "indexed frames", flush=True)


def main(root, full):
    presentation(root)
    check_bundle(root, full)
    demo = root / "train/tx09"
    assert read(demo / "plan.json")["config_sha256"] == sha(HERE / "rule94.json")
    assert check_case(demo, full)["scene"]["id"] == "tr09"
    media(root, "tx09", "train/tx09")
    counts = [row for tag in FORMAL for row in history(root / tag)]
    with (root / "phase_counts.csv").open(newline="", encoding="utf8") as f:
        for a, b in zip(csv.DictReader(f), counts, strict=True):
            assert set(a) == set(b)
            for k, v in b.items():
                if isinstance(v, float):
                    assert abs(float(a[k]) - v) < 1.0e-6
                else:
                    assert a[k] == str(v)
    inspect_release(root)
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        page(root, tmp / "review.html", tmp / "summary.csv")
        assert sha(tmp / "summary.csv") == sha(root / "summary.csv")
        assert sha(tmp / "review.html") == sha(HERE / "review.html")
    print(
        "PASS: bundle, original conditions, live observations, release diagnosis, table and player"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="omit per-tick contact recomputation")
    if not __debug__:
        p.error("run without -O")
    main(HERE / "evidence", not p.parse_args().quick)

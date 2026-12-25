"""Audit the delivered M0 snapshot without a GPU. Optional --raw checks server files."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "evidence"
REF = "8d4b3c334b4d2cdac0c2012a9de39143db673485"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(f):
    return json.loads((E / f).read_text(encoding="utf-8"))


def hashes(path):
    return {line[66:]: line[:64] for line in path.read_text().splitlines()}


def check_file(path, sha):
    check(hashlib.sha256(path.read_bytes()).hexdigest() == sha, str(path))


def verify(raw=None):
    recorded = hashes(E / "raw.sha256")
    for file, sha in recorded.items():
        if not file.endswith(".npz"):
            check_file(E / file, sha)
        if raw is not None:
            check_file(raw / file, sha)
    capture = read("preflight.log")
    check(read("preflight.json")["exit_code"] == capture["simulated_frames"] == 0
          and capture["graph_captured"] is True, "preflight")
    check(capture["contact"]["self_contact"] and capture["contact"]["soft_self_contact"], "contact")
    inputs = read("inputs.json")
    check(inputs["ref"] == REF and capture["loaded_aot"], "version")
    for lib in capture["loaded_aot"]:
        rel = Path(lib["file"]).relative_to(read("preflight.json")["cwd"]).as_posix()
        check(inputs["sha256"][rel] == lib["sha256"], rel)
    for f, sha in capture["input_hashes"].items():
        check(inputs["sha256"]["experiments/contact/fixtures/franka-combined-thickness/" + f] == sha, f)

    cases = [("fold1", 1), ("fold4", 4), ("fold8", 8), ("repeat1", 1)]
    ref = recorded["fold1/0/trajectory.npz"]
    summary = read("summary.json")
    for (name, b), row in zip(cases, summary, strict=True):
        proc = read(name + ".json")
        report = read(name + "/report.json")
        meta = read(name + "/run.json")
        audit = read(name + "/audit.json")
        check(proc["exit_code"] == row["exit_code"] == 0 and row["passed"], name + " exit")
        check(row["run"] == name and b == row["B"] == report["worlds"] == meta["worlds"], name)
        check(report["execution"] == "concurrent" and len(report["execution_report"]) == b, "execution")
        check(report["outer"] == 5 and report["solver"]["inner"] == 10 and meta["dt"] == 1/120
              and meta["cloth_size_m"] == .37 and meta["cloth_vertices"] == 1681, "protocol")
        s = report["status"]
        worlds = s.get("worlds", [s])
        check(len(worlds) == b and all(w["completed"] == 600 and w["error"] == 0
                                       for w in [s, *worlds]), name + " clocks")
        check(len(report["transport"]) == len(audit) == row["finite"] == row["transport"] == b, name)
        for i, (t, a) in enumerate(zip(report["transport"], audit, strict=True)):
            folder = f"{name}/{i}"
            fold, = t["folds"]
            check(t["no_early_release"] and (fold["begin_frame"], fold["opening_frame"]) == (180, 420)
                  and fold["max_hand_relative_drift_m"] < fold["patch_rest_diameter_m"]
                  and fold["patch_lift_m"] > 0, folder + " transport")
            check(read(folder + "/supported-grasp.json")["1"]["closure_complete"], folder + " grip")
            check(a["world"] == i and a["sha256"] == recorded[folder + "/trajectory.npz"] == ref,
                  folder + " hash")
            check(set(a["arrays"]) == {"q", "pose", "commands", "dt"} and
                  all(v["finite"] and v["bitwise_equal_B1"] for v in a["arrays"].values()), folder)
        seg = report["segments"]
        ms = sum(t["gpu_ms"] for t in seg)
        check(sum(t["frames"] for t in seg) == 600 and math.isclose(ms, report["gpu_ms"]), name)
        wall = 600*b/report["wall_s"]
        gpu = 600000*b/ms
        check(math.isclose(wall, row["wall_steps_s"]) and math.isclose(gpu, report["world_steps_s"])
              and math.isclose(gpu, row["world_steps_s"]), name + " rates")
        with (E / (name + ".csv")).open(newline="") as f:
            samples = list(csv.DictReader(f))
        peak = max(int(t["used_bytes"]) for t in samples)/2**20
        check(peak == proc["peak_MiB"] == row["peak_MiB"] and len(samples) == proc["samples"], name)
        print(f"{name}: {b}/{b} x 600 steps, wall {wall:.2f}, GPU {gpu:.2f}, {peak:.2f} MiB")
    with (E / "height_B1.csv").open(newline="") as f:
        frames = list(csv.DictReader(f))
    check([int(r["frame"]) for r in frames] == list(range(601)), "release frames")
    check(all(float(r["vertical_gap_mm"]) > 0 for r in frames[466:]), "post-release separation")
    print("PASS: M0 snapshot" + (" and raw file hashes" if raw else " (raw NPZ not read)"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, help="location of the original server result set")
    verify(parser.parse_args().raw)

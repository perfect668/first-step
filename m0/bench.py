"""Run unmodified EnJade M0 in isolated child processes, with external GPU telemetry."""
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time
import traceback

import numpy as np
import pynvml as nv

REF = "8d4b3c334b4d2cdac0c2012a9de39143db673485"
ENTRY = "experiments/contact/run_franka_gpu.py"
FOLD = ["--tilted-fold", "--first-fold-only", "--frame-timing"]
HERE = Path.cwd()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def execute(base, name, args, device):
    cmd = [sys.executable, ENTRY, *args]
    start = time.monotonic()
    samples = []
    record = dict(command=shlex.join(cmd), cwd=str(HERE), start_utc=utc())
    print(name, record["command"], flush=True)
    with (base / f"{name}.log").open("xb") as log:
        def sample():
            info = nv.nvmlDeviceGetMemoryInfo(device)
            samples.append((round(time.monotonic() - start, 6), info.used, info.free))

        sample()
        with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT) as child:
            while child.poll() is None:
                sample()
                time.sleep(.02)
            sample()
        record.update(exit_code=child.returncode, end_utc=utc(),
                      process_s=samples[-1][0], nvml_index=0, sampling_target_ms=20,
                      scope="whole device, all processes included, sampled maximum",
                      baseline_MiB=samples[0][1] / 2**20,
                      peak_MiB=max(r[1] for r in samples) / 2**20, samples=len(samples),
                      max_gap_ms=round(max(np.diff([r[0] for r in samples])) * 1000, 3))
    with (base / f"{name}.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["elapsed_s", "used_bytes", "free_bytes"])
        w.writerows(samples)
    save(base / f"{name}.json", record)
    return record


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(out, b, baseline):
    report = json.loads((out / "report.json").read_text())
    meta = json.loads((out / "run.json").read_text())
    require(report["worlds"] == meta["worlds"] == b and report["execution"] == "concurrent", "batch")
    require(report["status"]["completed"] == 600 and report["status"]["error"] == 0, "status")
    require(meta["inner"] == 10 and meta["outer"] == 5 and meta["cloth_vertices"] == 1681
            and meta["cloth_size_m"] == .37 and meta["dt"] == 1/120, "unexpected scene")
    require(len(report["transport"]) == b and
            all(t["no_early_release"] is True and len(t["folds"]) == 1
                for t in report["transport"]), "transport")
    require(sum(seg["frames"] for seg in report["segments"]) == 600, "timing windows")
    require(report["wall_s"] > 0 and report["gpu_ms"] > 0, "timing")
    require(np.isclose(report["world_steps_s"], b * 600000 / report["gpu_ms"]), "GPU rate")
    arrays = []
    for world in range(b):
        f = out / str(world) / "trajectory.npz"
        rec = dict(world=world, file=str(f), sha256=sha(f), arrays={})
        with np.load(f, allow_pickle=False) as z, np.load(baseline, allow_pickle=False) as ref:
            require(set(z.files) == set(ref.files) == {"q", "pose", "commands", "dt"}, "keys")
            require(z["dt"].item() == 1/120, "dt")
            for k in z.files:
                x, y = z[k], ref[k]
                require(x.shape == y.shape and x.dtype == y.dtype, k + " schema")
                if k != "dt":
                    require(x.shape[0] == (600 if k == "commands" else 601), k + " frames")
                require(np.isfinite(x).all(), f"non-finite {world}/{k}")
                rec["arrays"][k] = dict(shape=list(x.shape), dtype=str(x.dtype), finite=True,
                    bitwise_equal_B1=x.tobytes() == y.tobytes(),
                    max_abs_diff_B1=float(np.abs(x-y).max()))
                if k == "q":
                    require(x.shape[1] >= 1681 and x.shape[2] == 3, "cloth topology")
                    err = np.linalg.norm(x[:, :1681] - y[:, :1681], axis=-1)
                    rec.update(max_cloth_delta_mm=float(err.max()*1000),
                               final_cloth_rms_mm=float(np.sqrt(np.mean(err[-1]**2))*1000))
        arrays.append(rec)
    save(out / "audit.json", arrays)
    return dict(completed=report["status"]["completed"], error=report["status"]["error"],
                transport=len(report["transport"]), no_early_release=True,
                finite=len(arrays), wall_s=report["wall_s"], wall_steps_s=b*600/report["wall_s"],
                world_steps_s=report["world_steps_s"], gpu_ms=report["gpu_ms"],
                max_cloth_delta_mm=max(r["max_cloth_delta_mm"] for r in arrays),
                all_arrays_bitwise_equal_B1=all(x["bitwise_equal_B1"] for r in arrays
                                                for x in r["arrays"].values()))


def run():
    require(subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == REF, "SHA")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], check=True)
    require(nv.nvmlDeviceGetCount() == 1, "M0 records a single visible physical GPU")
    gpu = nv.nvmlDeviceGetHandleByIndex(0)
    base = Path("results") / datetime.now(timezone.utc).strftime("m0_%Y%m%dT%H%M%S%fZ")
    base.mkdir(parents=True, exist_ok=False)
    print("RESULTS", base.resolve(), flush=True)
    frozen = Path(ENTRY).parent / "fixtures/franka-combined-thickness"
    files = [Path(ENTRY), Path("experiments/robot/fold_transport.py"),
             Path("experiments/contact/maximal_scalar/supported_grasp.py"),
             Path("examples/franka_fold_plan.py"), *frozen.glob("*"),
             *Path("build/native").rglob("*.so"), *Path("build/native").rglob("*manifest.json")]
    save(base / "inputs.json", dict(ref=REF, gpu=nv.nvmlDeviceGetName(gpu),
                                   sha256={str(p): sha(p) for p in sorted(files) if p.is_file()}))
    verify = execute(base, "preflight", ["--verify-setup", "--verify-capture"], gpu)
    require(verify["exit_code"] == 0, "preflight failed, see preflight.log")
    raw = (base / "preflight.log").read_text()
    start = raw.rfind("{", 0, raw.index('"input_hashes"'))
    check, _ = json.JSONDecoder().raw_decode(raw[start:])
    require(check["graph_captured"] and check["simulated_frames"] == 0, "capture")
    require(check["loaded_aot"] and all(Path(lib["file"]).is_relative_to(HERE / "build/native")
            and sha(Path(lib["file"])) == lib["sha256"] for lib in check["loaded_aot"]), "local AOT")
    rows = []
    for name, b in [("fold1", 1), ("fold4", 4), ("fold8", 8), ("repeat1", 1)]:
        out = base / name
        args = [*FOLD, "--worlds", str(b), "--execution", "concurrent", "--output", str(out)]
        record = execute(base, name, args, gpu)
        row = dict(run=name, B=b, exit_code=record["exit_code"], peak_MiB=record["peak_MiB"])
        try:
            require(record["exit_code"] == 0, "upstream failed, inspect process log")
            row.update(validate(out, b, base / "fold1/0/trajectory.npz"), passed=True)
        except Exception:
            row.update(passed=False, failure=traceback.format_exc())
        rows.append(row)
        save(base / "summary.json", rows)
        print(json.dumps(row), flush=True)
        if not row["passed"]:
            break  # never scale past an unresolved error
    return 0 if len(rows) == 4 and all(r["passed"] for r in rows) else 1


if __name__ == "__main__":
    nv.nvmlInit()
    try:
        sys.exit(run())
    finally:
        nv.nvmlShutdown()

"""Derive post-release height checks and save the evidence subset, never raw NPZ."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np


def heights(base):
    folder = base / "fold1/0"
    with np.load(folder / "model.npz") as f:
        bodies = json.loads(str(f["metadata"]))["bodies"]
    with np.load(folder / "trajectory.npz") as t:
        q, pose = t["q"], t["pose"]
        dt = float(t["dt"])
    cloth = q[:, :1681, 2]
    heights = []
    for j in (8, 9):
        local = np.asarray(bodies[j]["points"])
        z = local @ pose[:, j, 3:].reshape(-1, 3, 3)[:, :, 2:3] + pose[:, j, 2, None, None]
        heights.append(z.min(axis=(1, 2)))
    fingers = np.minimum(*heights)
    with (base / "height_B1.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "time_s", "cloth_top_mm", "finger_bottom_mm",
                         "vertical_gap_mm"])
        for k, top in enumerate(cloth.max(axis=1)):
            writer.writerow([k, round(k*dt, 7), round(float(top)*1000, 5),
                             round(fingers[k]*1000, 5), round((fingers[k]-top)*1000, 5)])


def export(base, dest):
    heights(base)
    dest.mkdir(parents=True, exist_ok=False)
    files = ["inputs.json", "summary.json", "height_B1.csv", "first_fold.png", "first_fold.mp4"]
    for case in ["preflight", "fold1", "fold4", "fold8", "repeat1"]:
        files.extend(case + ext for ext in [".json", ".csv", ".log"])
        if case != "preflight":
            files.extend(f"{case}/{name}.json" for name in ("report", "run", "audit"))
            files.extend(str(p.relative_to(base)) for p in (base / case).glob("*/supported-grasp.*"))
    for f in files:
        (dest / f).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(base / f, dest / f)
    print("Exported", len(files), "files from", base.resolve())
    print("SHA-256", hashlib.sha256((dest / "summary.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("dest", type=Path)
    opt = parser.parse_args()
    export(opt.base, opt.dest)

"""M9.4 file conventions, scene provenance, unpinned initial material grid (SI)."""

from pathlib import Path
import hashlib
import json
import os
import csv
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
Z = Path(os.environ.get("Z", HERE / "evidence"))
FORMAL = ("va00", "va01", "va02", "va03")
OBS = "仿真真值输入"
WAIT_SECONDS = 12


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def encode(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x))


def dump(p, obj):
    Path(p).write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, default=encode, indent=2) + "\n",
        encoding="utf-8",
    )


def rows(p, data):
    with Path(p).open("w", newline="", encoding="utf-8") as out:
        w = csv.DictWriter(out, dict.fromkeys(k for row in data for k in row), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def transform(points, t):
    return points @ t[:3, :3].T + t[:3, 3]


def local(points, t):
    return (points - t[:3, 3]) @ t[:3, :3]


def initial(case):
    from simulation import config, grid

    record = next(x for x in read(PROJECT / "m7/split.json")["scenes"] if x["id"] == case)
    np.random.seed(record["seed"])
    cfg = config()
    b = cfg["blanket"]
    b["center"][0] += record["x_mm"] * 0.001
    b["center"][1] += record["y_mm"] * 0.001
    b["yaw_deg"] = record["yaw_deg"]
    a = np.array(b["center"])
    data = grid(b["center"], b["size"], b["count"])
    s, c = np.sin(np.deg2rad(b["yaw_deg"])), np.cos(np.deg2rad(b["yaw_deg"]))
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    if b["yaw_deg"]:
        data["rest"] = ((data["rest"].astype(float) - a) @ rot.T + a).astype("f")
    # M7 teacher is checked for identity only. No dynamic state is imported.
    teacher = Path(os.environ["O"]) / "teacher" / case
    if (teacher / "condition.json").exists():
        assert read(teacher / "condition.json")["scene"] == record
    if (teacher / "mesh.npz").exists():
        with np.load(teacher / "mesh.npz") as ref:
            for name, val in data.items():
                np.testing.assert_array_equal(val, ref[name])
    assert not data["pinned"].size and len(data["rest"]) == 1891
    data["uv"] = (
        np.stack(np.meshgrid(np.arange(61), np.arange(31), indexing="ij"), -1).reshape(-1, 2) * 0.03
    )
    return record, cfg, data

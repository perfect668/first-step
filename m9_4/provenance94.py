"""Inspect the actual imports, the H1 data, original scene records and installed driver."""

import os
import subprocess
import sys
import shutil
import importlib.metadata as im
from datetime import datetime, timezone
from core94 import Z, HERE, PROJECT, FORMAL, read, dump, sha, initial
from pathlib import Path
from motion import Kinematics
from agx94 import Geometry, FORCE
import enjade
import simulation
import motion
import audit
import h1
import score
import cloth


def output(*args):
    proc = subprocess.run(args, capture_output=True, text=True, check=False)
    return proc.stdout.strip() if not proc.returncode else None


def inspect():
    lib = Path(os.environ["M5_LIB"])
    root = PROJECT.parent
    base = read(HERE / "baseline.json")
    diffs = [
        key
        for key, value in base["source"].items()
        if not (PROJECT / key).is_file() or sha(PROJECT / key) != value
    ]
    scene, c, m = initial("tr00")
    cases = [initial(k)[0] for k in FORMAL]
    k = Kinematics(c)
    geo = Geometry(k)
    care = Path(c["care_root"])
    files = [
        "carespace/xyy_spec.py",
        "mj41/fixtures.json",
        "mj41/manikin/contact.json",
        "assets/h1/controller07.urdf",
        "assets/h1/reference.json",
    ]
    for name in ("assets/h1/mesh", "assets/appearance/xyy", "mj41/manikin"):
        files.extend(
            str(x.relative_to(care))
            for x in sorted((care / name).rglob("*"))
            if x.is_file() and x.suffix.lower() in (".stl", ".glb")
        )
    versions = {}
    for name in ("numpy", "scipy", "warp-lang", "Pillow", "enjade"):
        try:
            versions[name] = im.version(name)
        except im.PackageNotFoundError:
            versions[name] = "source"
    info = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        root=str(root),
        result=str(Z),
        python=sys.version,
        executable=sys.executable,
        os=output("uname", "-srmo"),
        packages=versions,
        ffmpeg=output("ffmpeg", "-version").splitlines()[0],
        nvcc=output("nvcc", "--version"),
        gxx=output("g++", "-dumpfullversion"),
        gpu=output("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"),
        free_GiB=round(shutil.disk_usage(Z).free / 2**30, 2),
        modules={
            a.__name__: a.__file__ for a in (h1, enjade, simulation, cloth, motion, audit, score)
        },
        reference=base["commit"],
        source_count=len(base["source"]),
        drift=diffs,
        enjade=output("git", "-C", str(root / "enjade"), "rev-parse", "HEAD"),
        enjade_src_changes=output(
            "git", "-C", str(root / "enjade"), "status", "--short", "--", "src"
        ),
        carespace=output("git", "-C", str(care), "rev-parse", "HEAD"),
        assets={p: sha(care / p) for p in files},
        libraries={name: sha(lib / name) for name in ("intersect.so", "vertical.so", "depth.so")},
        lib=lib,
        drive_limit_N=geo.effort,
        command_N=FORCE,
        mass_kg=geo.mass,
        com_m=geo.com,
        inertia=geo.I,
        slider_limits=k.slider,
        tool=geo.kin.r.tool,
        palm=geo.base,
        zero_sliders=geo.rest,
        topology=[len(m["rest"]), len(m["faces"])],
        validations=cases,
        steps_per_second=c["blanket"]["hz"],
    )
    print("GPU", info["gpu"], "EnJade", info["enjade"], "CareSpace", info["carespace"])
    print("source count", info["source_count"], "differences", diffs)
    print("asset count", len(info["assets"]), "force", geo.effort, "mass", geo.mass)
    return info


if __name__ == "__main__":
    target = Z / "environment.json"
    record = inspect()
    if target.exists():
        target = (
            Z
            / "logs"
            / ("environment_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".json")
        )
    dump(target, record)
    print(target)

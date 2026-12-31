"""Stage compact evidence without copying any original CAD or credentials."""

import argparse
import shutil
from core94 import Z, FORMAL, read, dump, sha
from verify94 import verify
from continuity94 import verify as verify_hold

REQUIRED = (
    "config.json",
    "scene.json",
    "steps.json",
    "audit.json",
    "metrics.json",
    "witness.npz",
    "motion.npz",
    "diagnostics.json",
    "raw_manifest.json",
    "verdict.json",
)
OPTIONAL = ("continuous.npz", "plan.json", "grip.csv", "ik.csv", "review.json", "sections.png")


def stage(tags, destination):
    destination.mkdir(parents=True, exist_ok=False)
    for tag in tags:
        src = Z / tag
        target = destination / tag
        target.mkdir()
        report = read(src / "verdict.json")
        for name in REQUIRED + OPTIONAL:
            if name in REQUIRED or (src / name).is_file():
                shutil.copyfile(src / name, target / name)
        if tag in FORMAL:
            assert (target / "plan.json").is_file()
        if report["grips"]:
            for name in ("continuous.npz", "grip.csv", "sections.png"):
                assert (target / name).is_file()
        raw = read(src / "raw_manifest.json")
        for p in target.iterdir():
            if p.name in raw["sha256"]:
                assert sha(p) == raw["sha256"][p.name], p
        verify(target)
        verify_hold(target)
    dump(
        destination / "inventory.json",
        {
            str(p.relative_to(destination)): sha(p)
            for p in sorted(destination.glob("*/*"))
            if p.is_file()
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("staging_name", type=str)
    p.add_argument("cases", nargs="+")
    a = p.parse_args()
    if not a.staging_name.isalnum():
        p.error("use a new alphanumeric staging name")
    stage(a.cases, Z / a.staging_name)

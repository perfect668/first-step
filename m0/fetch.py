"""Extract pinned Noble packages into a private prefix, without running maintainer scripts."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import subprocess

cache = Path("deps/cache")
cache.mkdir(parents=True, exist_ok=True)


def download(item):
    name, (url, sha, size) = item
    deb = cache / (name + ".deb")
    if not deb.exists() or deb.stat().st_size != size:
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "15",
                        "--max-time", "900", "-o", deb, url], check=True)
    with deb.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"checksum failure: {name}")
    print("verified", name, size, flush=True)
    return deb


packages = json.loads(Path(__file__).with_name("toolchain.json").read_text())
with ThreadPoolExecutor(10) as jobs:
    for deb in jobs.map(download, packages.items()):
        subprocess.run(["dpkg-deb", "-x", deb, "deps/sysroot"], check=True)
        print("extracted", deb.stem, flush=True)

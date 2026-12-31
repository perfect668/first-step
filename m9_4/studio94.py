"""Presentation-only H1 material pass for saved M9.4 trajectories.

Render from geometry with the M7 finish and bedside view. The original M4
rasterizer, the frozen M9.4 playback code and every saved state stay intact.
"""

from collections import Counter
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from core94 import HERE, PROJECT, Z, read, sha
from appearance7 import category
from film7 import SCENE
from film94 import Replay as Original, WIDE
from render import View, library

FINISH = read(PROJECT / "m7/config/cameras.json")["render"]["h1_finish"]
assert FINISH["version"] == "white-arms-v2"
VIEW = dict(SCENE, center=[-0.06, -0.27, 0.72], span=3.01)
MODES = {"arm": 3, "adapter": 4, "gripper": 4}

# Colour and illumination only, after projection, z test and normal calculation.
# Tag the white plastic via negative R in the internal radiance buffer, so the
# extra diffuse lighting attenuates shadow contrast only on the white arms.
LIGHTS = """
    if (a.mode==3.f) {
        V fill=V{.85f,.67f,.31f}.unit();
        float E=.47f+.08f*n.z+.27f*max(0.f,n.dot(light))
                +.19f*max(0.f,n.dot(eye))+.14f*max(0.f,n.dot(fill));
        float reflection=9.f*powf(max(0.f,n.dot(half)),24)+5.f*rim*rim;
        color=base*sqrtf(E)+V{reflection,reflection,reflection};
        color.x=-color.x;
    } else if (a.mode==4.f) {
        float reflection=22.f*powf(max(0.f,n.dot(half)),18)+8.f*rim*rim;
        color=base*(sh+.16f)+V{reflection,reflection,reflection};
    }
"""
OCCLUSION = """
    if (p.beauty.x<0) {
        p.beauty.x=-p.beauty.x;
        col=p.beauty*(.58f+.42f*fac);
    }
"""


@lru_cache(None)
def studio():
    ref = PROJECT / "m4/draw.cc"
    assert sha(ref) == read(HERE / "baseline.json")["source"]["m4/draw.cc"]
    source = ref.read_text(encoding="utf8")
    for key, extra in [
        ("V color=base*sh+V{spec,spec,spec};", LIGHTS),
        ("V col=p.beauty*fac;", OCCLUSION),
    ]:
        assert source.count(key) == 1
        source = source.replace(key, key + extra)
    with tempfile.TemporaryDirectory() as temp:
        binary = Path(temp) / "studio.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-fopenmp",
                "-std=c++17",
                "-ffast-math",
                "-fPIC",
                "-shared",
                "-x",
                "c++",
                "-",
                "-o",
                str(binary),
            ],
            input=source,
            text=True,
            check=True,
        )
        lib = ct.CDLL(str(binary))
    for name in ("raster", "finish"):
        fn = getattr(lib, name)
        proto = getattr(library(), name)
        fn.argtypes = proto.argtypes
        fn.restype = proto.restype
    return lib


def finish(geom):
    parts = Counter()
    links = {}
    for name, v, (points, faces) in geom:
        key = category(name)
        if not key:
            continue
        parts[key] += 1
        # Columns 0:8 are positions, normals and UV. The face index buffer
        # stays shared. Only the material and surface code are written.
        xyz = points[:, :8].copy()
        points[:, 8:11] = FINISH[key]
        points[:, 11] = MODES[key]
        assert np.array_equal(points[:, :8], xyz)
        assert (points[:, 8:11] == np.asarray(FINISH[key])).all()
        links[name] = FINISH[key]
    assert parts == {"arm": 16, "adapter": 4, "gripper": 6} and len(links) == 24
    return links


class Replay(Original):
    def __init__(self, folder, aa=2):
        super().__init__(folder, aa)
        self.appearance = finish(self.cam.geom)
        self.cam.main = View(self.cam.room, WIDE, "overview", override=VIEW, aa=aa)
        self.cam.main.lib = self.cam.hand.lib = studio()


def preview(tag, ticks):
    root = Z / tag
    images = Z / "tmp" / "preview"
    images.mkdir(exist_ok=True)
    view = Replay(root)
    for t in ticks:
        rate = 0.4 if t in [1882, 6097] else 1.0
        frame = view.draw(t, rate)
        frame.save(images / (f"{tag}-{t}.png"), compress_level=1)
        print(tag, t, flush=True)


def _init(root, aa):
    global _view
    _view = Replay(root, aa)


def _frame(tick, rate):
    return _view.draw(tick, rate).tobytes()


def audit_sources(root):
    sources = read(root / "raw_manifest.json")["sha256"]
    records = {}
    for name in (
        "mesh.npz",
        "raw.npz",
        "motion.npz",
        "steps.json",
        "metrics.json",
        "verdict.json",
        "rays.npz",
    ):
        records[name] = sha(root / name)
        assert records[name] == sources[name], name
    return records


def encode(tag, workers, aa):
    from collections import deque
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    from core94 import dump, rows
    from encode94 import timeline

    root = Z / tag
    out = root / "white.mp4"
    if out.exists() or out.with_suffix(".csv").exists():
        raise FileExistsError(out)
    records = audit_sources(root)
    sequence = timeline(root)
    print(tag, len(sequence), "frames", workers, "workers", flush=True)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "1920x1080",
        "-framerate",
        "24",
        "-i",
        "pipe:0",
        "-an",
        "-vf",
        "scale=out_color_matrix=bt709,format=yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-threads",
        "3",
        "-preset",
        "veryfast",
        "-g",
        "48",
        "-movflags",
        "+faststart",
        "-n",
        str(out),
    ]
    with (
        ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init,
            initargs=(root, aa),
        ) as pool,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc,
    ):
        pending = deque()

        def submit(item):
            pending.append(pool.submit(_frame, item["tick"], item["rate"]))

        it = iter(sequence)
        for row in sequence[: workers * 2]:
            submit(next(it))
        for n, item in enumerate(sequence):
            enc.stdin.write(pending.popleft().result())
            new = next(it, None)
            if new is not None:
                submit(new)
            if n % 180 == 0:
                print(n, item["tick"], flush=True)
        enc.stdin.close()
        if enc.wait() != 0:
            raise RuntimeError("encoder error")
    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "csv=p=0",
            str(out),
        ]
    )
    assert int(probe) == len(sequence)
    rows(out.with_suffix(".csv"), sequence)
    old = root / "replay.csv"
    if old.is_file():
        assert old.read_bytes() == out.with_suffix(".csv").read_bytes()
    assert records == audit_sources(root)
    result = dict(
        tag=tag,
        source=records,
        frames=len(sequence),
        camera=VIEW,
        finish=FINISH,
        output=sha(out),
        schedule=sha(out.with_suffix(".csv")),
        same_timeline=old.is_file(),
        renderer=sha(Path(__file__)),
        antialias=aa,
    )
    dump(root / "white.json", result)
    print(result["output"], flush=True)
    print(result["schedule"], flush=True)
    print(sha(root / "white.json"), flush=True)


if __name__ == "__main__":
    import argparse
    import os

    os.environ["OMP_THREAD_LIMIT"] = "2"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "tag", choices=("va00", "va01", "va02", "va03", "tx09", "l01", "b10", "b11")
    )
    parser.add_argument("--aa", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--preview", type=int, nargs="+")
    args = parser.parse_args()
    if not __debug__ or min(args.workers, args.aa) < 1:
        parser.error("use positive counts and run without -O")
    if args.preview:
        preview(args.tag, args.preview)
    else:
        encode(args.tag, args.workers, args.aa)

"""24 fps synchronized H.264. Report every displayed tick and every speed change."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
from core94 import Z, read, rows, sha
from film94 import Replay, ALL

FPS = 24


def timeline(root):
    info = read(root / "steps.json")
    assert info["hz"] == 120
    out = []
    for event in info["events"]:
        phase = event["phase"]
        stage = phase.removeprefix("re_")
        stride = 5
        if phase in ("S1", "S2"):
            stride = 30
        elif stage in ("insert", "close", "press", "open"):
            stride = 2
        elif stage in ("approach", "mid", "mid0", "park", "return", "withdraw"):
            stride = 8
        last = event["tick"]
        first = last if phase == "S0" else event["start"]
        # Keep exact phase endpoints including the frame just before open.
        for tick in reversed(range(last, first - 1, -stride)):
            out.append(dict(frame=len(out), tick=tick, phase=phase, rate=stride / 5))
    assert all(a["tick"] < b["tick"] for a, b in zip(out, out[1:]))
    return out


def worker(root, output, seq, aa):
    view = Replay(root, aa)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{ALL[0]}x{ALL[1]}",
        "-framerate",
        str(FPS),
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
        "18",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-g",
        "48",
        "-movflags",
        "+faststart",
        "-n",
        str(output),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for n, row in enumerate(seq):
            im = view.draw(row["tick"], row["rate"])
            proc.stdin.write(im.tobytes())
            if n % 75 == 0:
                print(output.name, n, len(seq), row["tick"], flush=True)
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("encoding failed")


def encode(root, output, count, aa):
    schedule = timeline(root)
    count = min(count, len(schedule))
    assert count >= 1 and not output.exists()
    with tempfile.TemporaryDirectory(dir=root.parent / "tmp") as tmp:
        tmp = Path(tmp)
        jobs = []
        for n, part in enumerate(np.array_split(np.arange(len(schedule)), count)):
            fn = tmp / f"part{n:02d}.mp4"
            cmd = [
                sys.executable,
                "-Bu",
                __file__,
                root.name,
                "--aa",
                str(aa),
                "--output",
                str(fn),
                "--range",
                str(part[0]),
                str(part[-1] + 1),
            ]
            jobs.append((fn, cmd))

        def launch(job):
            subprocess.run(job[1], check=True, env={**os.environ, "OMP_THREAD_LIMIT": "2"})

        print(root.name, len(schedule), "frames", count, "workers", flush=True)
        with ThreadPoolExecutor(max_workers=count) as pool:
            list(pool.map(launch, jobs))
        text = tmp / "concat.txt"
        text.write_text("".join(f"file '{f.name}'\n" for f, _ in jobs))
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-v",
                "error",
                "-f",
                "concat",
                "-i",
                str(text),
                "-an",
                "-c:v",
                "copy",
                "-movflags",
                "+faststart",
                "-n",
                str(output),
            ],
            check=True,
        )
    decoded = subprocess.check_output(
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
            str(output),
        ]
    )
    assert int(decoded) == len(schedule)
    rows(output.with_suffix(".csv"), schedule)
    print(output.name, sha(output), output.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--aa", default=2, type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--range", type=int, nargs=2)
    args = parser.parse_args()
    root = Z / args.tag
    output = args.output or root / "replay.mp4"
    if args.range:
        worker(root, output, timeline(root)[slice(*args.range)], args.aa)
    else:
        encode(root, output, args.workers, args.aa)

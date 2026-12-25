"""Export a small review set from the original run. Never export CAD or NPZ."""
from pathlib import Path
import csv
import json
import shutil
import subprocess
import sys

import numpy as np


def free_points(run, dest):
    """Compare only unbound vertices against hold. Exclude the initial grasp IDs throughout."""
    stats = []
    for label in ("low", "high"):
        with np.load(run / (label + "_normal.npz")) as data:
            free = ~data["bound"][0, 0]
            q = data["q"].astype(float)[:, :, free, :]
            for i, action in enumerate(data["order"]):
                for tick in range(len(q)):
                    dist = np.linalg.norm(q[tick, i] - q[tick, 0], axis=-1) * 1000
                    stats.append(dict(observation=label, action=action, world=i, tick=tick,
                        free_vertices=len(dist), rms_vs_hold_mm=np.sqrt(np.mean(dist**2)),
                        max_vs_hold_mm=dist.max(), above_1mm=int(np.sum(dist>1))))
    with (dest/"free_response.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)


def export(run, dest):
    dest.mkdir(exist_ok=False, parents=True)
    for pat in ("*.json","*.csv","*.mp4","*.png","environment.txt","simulation.log"):
        for p in run.glob(pat):
            shutil.copyfile(p, dest/p.name)
    free_points(run, dest)
    videos = {}
    for name, count in [("four_worlds.mp4",288), ("H1.mp4",217)]:
        v = str(dest/name)
        subprocess.run(["ffmpeg","-v","error","-xerror","-i",v,"-f","null","-"],check=True)
        meta = json.loads(subprocess.check_output(["ffprobe","-v","error","-of","json",
            "-show_entries","stream=codec_name,width,height,nb_frames,duration",v]))
        if int(meta["streams"][0]["nb_frames"])!=count:
            raise ValueError(meta)
        videos[name] = meta["streams"][0]
    (dest/"video_check.json").write_text(json.dumps(videos,indent=2)+"\n")


if __name__=="__main__":
    export(Path(sys.argv[1]),Path(sys.argv[2]))

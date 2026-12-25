"""Render the official mesh and recorded affine poses, without launching a solver."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

STILLS = {0: "Start", 180: "Grasp", 252: "Lift", 324: "Transport", 444: "Release", 600: "Final"}
INK = "#14293e"
MUTED = "#536578"
BLUE = "#135fb2"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans"


def label(draw, origin, text, size, fill=INK, bold=False, anchor="la"):
    font = ImageFont.truetype(FONT + ("-Bold.ttf" if bold else ".ttf"), size)
    draw.text(origin, text, fill=fill, font=font, anchor=anchor)


def unit(v):
    return np.array(v) / np.linalg.norm(v)


class Replay:
    def __init__(self, folder, native):
        with np.load(folder / "trajectory.npz", allow_pickle=False) as t:
            self.q, self.poses, self.dt = t["q"][:, :1681], t["pose"], float(t["dt"])
        with np.load(folder / "model.npz", allow_pickle=False) as model:
            self.body = json.loads(str(model["metadata"]))["bodies"]
            tri = [model["tri_indices"]]
        self.points = [np.array(b["points"]) for b in self.body]
        offset = self.q.shape[1]
        self.nt = len(tri[0])
        self.materials = []
        for j, b in enumerate(self.body):
            tri.append(np.array(b["triangles"]) + offset)
            offset += len(b["points"])
            col = [81, 101, 122] if j != 7 else [48, 65, 83]
            if j >= 8:
                col = [251, 142, 45]
            self.materials.extend([col] * len(tri[-1]))
        self.faces = np.ascontiguousarray(np.concatenate(tri), dtype=np.int32)
        # One-cell border on the 41 x 41 rest grid, used only for visual orientation.
        ids = self.faces[:self.nt]
        self.seam = ((ids % 41 == 0) | (ids % 41 == 40) |
                     (ids // 41 == 0) | (ids // 41 == 40)).any(axis=1)
        self.draw = ct.CDLL(str(native)).draw
        self.draw.argtypes = [ct.c_int]*3 + [ct.c_void_p]*4
        self.draw.restype = None

    def geometry(self, k):
        return np.vstack([self.q[k]] + [p @ pose[3:].reshape(3, 3) + pose[:3]
                          for p, pose in zip(self.points, self.poses[k], strict=True)])

    def render(self, k, size, detail=False):
        w, h = size[0]*2, size[1]*2
        v = self.geometry(k)
        center = [.38, .0, .070]
        eye = unit([.54, -1, 1.03])
        span = .72
        if detail:
            center = self.poses[k, 8:10, :3].mean(0) + [0, 0, -.038]
            eye = unit([1, -.24, .25])
            span = .157
        right = unit(np.cross([0, 0, 1], eye))
        axes = np.array([right, np.cross(right, eye), eye])

        def project(points):
            return (np.asarray(points) - center) @ axes.T * (w / span) + [w/2, h/2, 0]

        screen = np.ascontiguousarray(project(v), dtype=np.float32)
        im = Image.new("RGB", (w, h), "#edf2f5")
        canvas = ImageDraw.Draw(im)
        for j in range(-14, 21):
            for points in ([[j*.05, -1, 0], [j*.05, 1, 0]], [[-1, j*.05, 0], [1.5, j*.05, 0]]):
                canvas.line(project(points)[:, :2].ravel().tolist(), "#d8e2e8", 2)
        if not detail:
            # A soft planar shadow gives a height cue. Only mesh coordinates affect faces.
            flat = self.q[k].copy()
            flat[:, :2] += flat[:, 2:] * [.20, .13]
            flat[:, 2] = 0
            shadow = Image.new("L", (w, h))
            mask = ImageDraw.Draw(shadow)
            for poly in project(flat)[self.faces[:self.nt], :2]:
                mask.polygon(poly.ravel().tolist(), fill=61)
            im.paste(INK, (0, 0, w, h), shadow.filter(ImageFilter.GaussianBlur(w * .009)))
        rgb = np.array(im, copy=True)
        a, b, c = v[self.faces].transpose(1, 0, 2)
        normal = np.cross(b-a, c-a)
        normal /= np.maximum(1.e-15, np.linalg.norm(normal, axis=1, keepdims=True))
        front = normal @ eye >= 0
        normal[~front] *= -1
        shade = .57 + .43*np.maximum(0, normal @ unit([.4, -.5, 1]))
        cloth = np.where(front[:self.nt, None], [37, 115, 206], [35, 186, 177])
        cloth[self.seam] = [165, 227, 244]
        color = np.ascontiguousarray(np.clip(np.vstack([cloth, self.materials]) * shade[:, None],
                                              0, 255), dtype=np.float32)
        assert self.faces.min() >= 0 and self.faces.max() < len(v)
        self.draw(w, h, len(color), rgb.ctypes.data, screen.ctypes.data,
                  self.faces.ctypes.data, color.ctypes.data)
        return Image.fromarray(rgb).resize(size, Image.Resampling.LANCZOS)


def sheet(r, dest):
    im = Image.new("RGB", (1872, 1112), "white")
    d = ImageDraw.Draw(im)
    label(d, (32, 20), "Franka    /    First fold", 38, bold=True)
    label(d, (1840, 34), "EnJade     •     37 cm square     /     1,681 vertices     /     120 Hz",
          23, MUTED, anchor="ra")
    for i, (k, name) in enumerate(STILLS.items()):
        x, y = 32 + 608*(i % 3), 96 + 472*(i // 3)
        im.paste(r.render(k, (592, 400)), (x, y))
        label(d, (x, y+411), name, 24, bold=True)
        label(d, (x+592, y+414), f"Frame {k:03d}     {k*r.dt:.2f} s", 21, MUTED, anchor="ra")
    d.line((32, 1044, 1840, 1044), "#d8e2e8", 2)
    for x, color, name in [(32, BLUE, "Top face"), (257, "#23bab1", "Reverse face"),
                           (521, "#fa8e2d", "Fingers")]:
        d.rectangle((x, 1069, x+16, 1085), color)
        label(d, (x+26, 1064), name, 20, MUTED)
    label(d, (1840, 1064), "Recorded meshes    /    B = 1    /    World 0    /    5 cm grid",
          20, MUTED, anchor="ra")
    im.save(dest)


def video(r, dest):
    cmd = ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "1280x720", "-r", "30", "-i", "-", "-c:v", "libx264", "-threads", "3",
           "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-y", str(dest)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for k in range(0, 601, 4):
            im = Image.new("RGB", (1280, 720), "white")
            d = ImageDraw.Draw(im)
            label(d, (28, 16), "EnJade   /   Franka first fold", 30, bold=True)
            label(d, (1252, 21), "M0     •     B = 1     /     World 0", 21, MUTED, anchor="ra")
            im.paste(r.render(k, (850, 596)), (28, 76))
            im.paste(r.render(k, (348, 300), True), (904, 76))
            label(d, (904, 389), "Gripper detail", 21, MUTED)
            label(d, (904, 468), f"{k*r.dt:.2f} s", 45, BLUE, True)
            label(d, (904, 539), f"Frame {k:03d}  /  600", 26, bold=True)
            label(d, (904, 606), "37 cm   •   1,681 vertices", 21, MUTED)
            label(d, (904, 642), "Recorded at 120 Hz", 21, MUTED)
            d.rectangle((28, 693, 1252, 699), "#e2e9f1")
            d.rectangle((28, 693, 28 + round(1224*k/600), 699), BLUE)
            proc.stdin.write(im.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path, help="M0 results folder")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / "raster.so"
        subprocess.run(["g++", "-O3", "-fPIC", "-shared", str(Path(__file__).with_name("raster.cc")),
                        "-o", so], check=True)
        replay = Replay(args.base / "fold1/0", so)
        sheet(replay, args.base / "first_fold.png")
        if args.video:
            video(replay, args.base / "first_fold.mp4")

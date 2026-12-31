"""Synchronous views of accepted states. No image-space interpolation."""

import argparse
import csv
import time
import numpy as np
from PIL import Image, ImageDraw
from core94 import Z, read
from replay import box, font, unit
from render import Room, View, flat, blanket
from shots import compact, paint, raster, paint_mask
from motion import Kinematics
from audit import forward
from metrology94 import actual, topo, sections

DARK = "#0b1a2b"
PANEL = "#14283d"
INK = "#f5faff"
MUTED = "#a1b8ce"
TEAL = "#63e4cf"
GOLD = "#ffc461"
ORANGE = "#ff956f"
MAIN = dict(eye=[4.28, 1.56, 4.23], center=[-0.06, -0.25, 0.83], span=3.02)
TOP = dict(eye=[0.0, 0.0, 1.0], center=[-0.115, 0.0, 0.85], span=2.34)
ALL = (1920, 1080)
WIDE = (982, 796)
TILE = (854, 390)
PHASE = dict(
    S0="初始覆盖",
    approach="空爪靠近",
    insert="沿边伸入",
    close="闭合",
    press="闭合保持",
    lift="试提",
    proof="试提保持",
    lift_edge="提起被边",
    clear_rim="越过床沿",
    rim_wait="越沿保持",
    to_knee="向膝部搬运",
    turn="翻转被角",
    place="向对侧放被",
    hold="放手前保持",
    open="主动松开",
    free="松开后停留",
    release="退出夹口",
    clear_fold="离开被面",
    **{"return": "回撤"},
    withdraw="撤手",
    outside="退出床沿",
    S1="掀开后静置",
    mid="绕行至上方",
    mid0="绕行至上方",
    free_fold="提起褶边",
    high="越过膝部",
    spread="向床尾展开",
    foot="覆盖小腿",
    drape="铺回床侧",
    leave="退出夹口",
    clear="离开床侧",
    park="空爪归位",
    S2="盖回后静置",
    carry="带载横移",
    out="撤手后观察",
)


def caption(draw, x, y, s, size, color=INK, bold=False, anchor="lm"):
    draw.text((x, y), s, font=font(size, bold), anchor=anchor, fill=color)


def label(draw, x, y, text):
    face = font(21, True)
    length = draw.textlength(text, font=face)
    draw.rounded_rectangle((x, y, x + length + 30, y + 40), radius=9, fill=DARK)
    caption(draw, x + 15, y + 19, text, 21, bold=True)


def slice_cloth(cloth, T):
    """One camera-only half-space cut. Interpolate the original mesh attributes."""
    v, f = cloth
    x = (v[:, :3] - T[:3, 3]) @ T[:3, 0]
    level = x[f]
    keep = level >= 0.0
    count = keep.sum(1)
    verts = [v]
    faces = [f[count == 3]]
    lines = []
    offset = len(v)
    for n in (1, 2):
        sel = np.flatnonzero(count == n)
        if not len(sel):
            continue
        part = f[sel]
        lone = np.argmax(keep[sel] if n == 1 else ~keep[sel], axis=1)
        j = np.arange(len(sel))
        a, b, c = [part[j, (lone + s) % 3] for s in range(3)]

        def crossing(u):
            t = x[a] / (x[a] - x[u])
            return v[a] + t[:, None] * (v[u] - v[a])

        ab, ca = crossing(b), crossing(c)
        lines.append(np.stack([ab[:, :3], ca[:, :3]], axis=1))
        verts.extend([ab, ca])
        first_vertex, r = offset + j, offset + j + len(sel)
        if n == 1:
            faces.append(np.column_stack([a, first_vertex, r]))
        else:
            faces.extend(
                [np.column_stack([first_vertex, b, c]), np.column_stack([first_vertex, c, r])]
            )
        offset += 2 * len(sel)
    clipped = (
        np.ascontiguousarray(np.concatenate(verts), dtype="f"),
        np.ascontiguousarray(np.concatenate(faces), dtype="i"),
    )
    return clipped, np.concatenate(lines) if lines else np.empty((0, 2, 3))


def overlay_section(view, im, T, segments, probe):
    draw = ImageDraw.Draw(im)
    xy = view.xy(segments)
    valid = (xy.min(1) < view.size).all(1) & (xy.max(1) >= 0).all(1)
    for seg in xy[valid]:
        draw.line(tuple(seg.ravel()), fill="#734414", width=6)
    for seg in xy[valid]:
        draw.line(tuple(seg.ravel()), fill="#ffcb53", width=3)
    x0, y0 = view.xy(T[:3, 3])
    x1 = view.xy(T[:3, 3] - 0.01 * T[:3, 2])[0]
    scale = (x0 - x1) / 10.0
    for h in range(64, 338, 12):
        if abs(h - y0) > 19:
            draw.line((x0, h, x0, h + 6), fill="#3ac2be", width=2)
    draw.rounded_rectangle((x0 - 34 * scale - 25, 335, x0 + 86, 381), 9, fill=DARK)
    for mm in range(31):
        p = x0 - mm * scale
        size = 11 if mm % 10 == 0 else 7 if mm % 5 == 0 else 4
        draw.line((p, 337, p, 337 + size), fill=TEAL if mm == 0 else MUTED, width=2)
        if mm % 10 == 0:
            caption(draw, p, 362, str(mm) if mm else "0", 17, TEAL if mm == 0 else INK, True, "mm")
    caption(draw, x0 + 47, 359, "mm", 16, MUTED, False, "mm")
    if probe and probe["depth_mm"] is not None:
        center = probe["cuts"][1]["xyz_mm"]
        v = T[:3, 3] + T[:3, :3] @ center * 0.001
        x, y = view.xy(v)
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=TEAL, outline=DARK, width=2)
        draw.line((x, y - 8, x, y - 45, x + 10, y - 55), fill=TEAL, width=2)
        draw.rounded_rectangle((x - 26, y - 91, x + 48, y - 55), 7, fill=DARK)
        caption(draw, x + 11, y - 74, "布边", 17, TEAL, True, "mm")
        values = "三截面    " + "   /   ".join(f"{a['axial_mm']:.2f}" for a in probe["cuts"])
        length = draw.textlength(values + " mm", font=font(19, True))
        draw.rounded_rectangle((834 - length - 25, 17, 836, 55), 8, fill=DARK)
        caption(draw, 823, 35, values + " mm", 19, GOLD, True, "rm")
    return im


def side_camera(T, w, h, span=0.143):
    # Camera follows the tool, sight line close to the pad width direction.
    # Positive insertion points right in this view.
    X, Y, Z = T[:3, :3].T
    center = T[:3, 3] - 0.018 * Z
    z = unit(-X + 0.095 * Y + 0.065 * Z)
    x = unit(Z - z * (Z @ z))
    y = np.cross(x, z)
    view = np.stack([x * w / span, y * w / span, z])
    return np.ascontiguousarray(np.c_[view, [w * 0.5, h * 0.5, 0.0] - view @ center], dtype="f")


class Camera:
    def __init__(self, folder, d, m, aa=2):
        self.room = r = Room(folder)
        r.uv = m["uv"]
        self.H = forward(Kinematics(r.cfg), d["j"], np.zeros(len(d["j"])))
        self.geom = []
        for key, p, c in r.visual:
            if key.startswith("AR5-5_07"):
                c = [244, 246, 247]
            if "gripper" in key.lower() or "adapter" in key.lower():
                c = [40, 45, 52]
            self.geom.append((key, *compact(p, c)))
        self.main = View(r, WIDE, "overview", override=MAIN, aa=aa)
        self.top = View(r, TILE, "top", override=TOP, aa=aa)
        self.hand = View(
            r,
            TILE,
            "grasp",
            override=dict(eye=[-1.0, 0.0, 0.2], span=0.143, center=[0.45, -0.30, 0.91]),
            aa=aa,
        )
        self.floor = flat(box([0, 0, -0.07], [18, 18, 0.14]), [222, 230, 234])

    def scene(self, i, q, T, F, xy, covered, probe):
        moving, detail = [], []
        for key, v, mesh in self.geom:
            P = self.H[key][i]
            if key == "R_gripper_link1":
                P = F[0]
            if key == "R_gripper_link2":
                P = F[1]
            mesh[0][:, :3] = v @ P[:3, :3].T + P[:3, 3]
            moving.append(mesh)
            if key.startswith(("R_", "AR5-5_07R_link")):
                detail.append(mesh)
        cloth = blanket(self.room, q)
        main, top, hand = self.main, self.top, self.hand
        shadow = main.shadow.copy()
        raster(main, cloth, main.cache, shadow, 1)
        above = paint(top, [cloth], shadow)
        paint_mask(above, top, xy, covered)
        for g in moving:
            raster(main, g, main.cache, shadow, 1)
        whole = paint(main, [cloth] + moving, shadow)
        hand.cam = side_camera(T, hand.w, hand.h)
        cut, lines = slice_cloth(cloth, T)
        close = paint(hand, [cut] + detail, shadow, True)
        overlay_section(hand, close, T, lines, probe)
        return whole, close, above


def strip(draw, x, y, flag, content, unit="", color=INK):
    caption(draw, x, y, flag, 19, MUTED)
    face = font(33, True)
    caption(draw, x, y + 43, content, 33, color, True)
    if unit:
        caption(draw, x + draw.textlength(content, font=face) + 9, y + 48, unit, 19, MUTED)


class Replay:
    def __init__(self, folder, aa):
        self.root = folder
        self.raw = d = dict(np.load(folder / "raw.npz"))
        self.mesh = m = dict(np.load(folder / "mesh.npz"))
        self.adj = topo(m["faces"])
        self.cam = Camera(folder, d, m, aa)
        self.metric = read(folder / "metrics.json")
        self.t0 = int(d["tick"][0])
        self.hz = int(m["hz"])
        self.rays = dict(np.load(folder / "rays.npz"))
        self.masks = np.unpackbits(self.rays["mask"], axis=1, count=len(self.rays["xy"])).astype(
            bool
        )
        self.grips = self.metric["grips"]
        self.dt = {}
        if self.grips:
            with (folder / "grip.csv").open() as inp:
                self.dt = {int(row["tick"]): row for row in csv.DictReader(inp)}
        self.end = d["tick"][-1]
        assert np.array_equal(d["tick"], self.rays["tick"])
        self.keys = {v["tick"]: name for g in self.grips for name, v in g["checkpoints"].items()}

    def draw(self, tick, rate=1.0):
        i = int(tick) - self.t0
        d, m = self.raw, self.mesh
        name = str(d["phase"][i])
        second = name.startswith("re_")
        action = name.removeprefix("re_")
        T, F, gap = actual(d["pose"][i], m["com"], m["rest_link"])
        mask = self.masks[i]
        probe = None
        if int(d["closed"][i]):
            grip = self.grips[int(second)]
            probe = sections(d["q"][i], T, F, m, self.adj, grip["side"], np.array(grip["anchor"]))
        whole, close, above = self.cam.scene(i, d["q"][i], T, F, self.rays["xy"], mask, probe)
        board = Image.new("RGB", ALL, DARK)
        positions = [(32, 106), (1034, 106), (1034, 512)]
        for p, im in zip(positions, [whole, close, above]):
            board.paste(im, p)
        g = ImageDraw.Draw(board)
        g.rounded_rectangle((32, 26, 140, 79), 11, fill=TEAL)
        caption(g, 86, 51, "M9.4", 27, DARK, True, "mm")
        control = self.root.name in ("b10", "b11")
        desc = (
            {"b10": "床边夹提对照", "b11": "床边夹空对照"}[self.root.name]
            if control
            else "无绑定双指掀被与盖回"
        )
        caption(g, 162, 49, "H1  /  " + desc, 32, INK, True)
        split = "验证" if self.metric["case"]["split"] == "validation" else "开发"
        title = "仿真真值输入   ·   " + split + "  " + self.metric["case"]["id"]
        caption(g, 644, 53, title, 22, MUTED)
        part = "回盖" if second or name == "S2" else "掀被"
        if control:
            part = "对照"
        if name[0] == "S":
            part = name
        caption(g, 1034, 49, part + "   /   " + PHASE.get(action, action), 30, TEAL, True)
        caption(
            g,
            1886,
            51,
            f"{tick / self.hz:05.2f} s    ·    {rate:g}×    ·    帧 {tick}",
            22,
            INK,
            False,
            "rm",
        )
        label(g, 50, 124, "整机视角")
        label(g, 1052, 124, "右夹指局部剖视   /   X = 0")
        label(g, 1052, 530, "右小腿覆盖")
        # The overhead panel intentionally hides the arm to expose the ray mask.
        g.rounded_rectangle((1598, 530, 1868, 570), 8, fill=DARK)
        for off, color, txt in ((1616, "#4885cf", "已覆盖"), (1740, "#29c4ad", "已露出")):
            g.ellipse((off, 543, off + 14, 557), fill=color)
            caption(g, off + 24, 549, txt, 19)
        first = self.t0
        last = int(self.end)
        g.rounded_rectangle((32, 925, 1888, 931), 3, fill="#294158")
        g.rounded_rectangle(
            (32, 925, 32 + 1856 * (tick - first) / max(1, last - first), 931), 3, fill=TEAL
        )
        for h in self.grips:
            for event in ("command_start", "open_command"):
                p = 32 + 1856 * (h[event] - first) / max(1, last - first)
                g.ellipse((p - 6, 922, p + 6, 934), fill=GOLD if event == "command_start" else INK)
        binary = int(d["closed"][i])
        data = self.dt.get(int(tick))
        depth = None
        pressure = "—"
        if data and binary:
            if data["depth_mm"]:
                depth = float(data["depth_mm"])
            pressure = f"{float(data['minus_N']):.1f}  /  {float(data['plus_N']):.1f}"
        strip(
            g,
            36,
            972,
            "二值指令",
            "1  全力闭合" if binary else "0  松开",
            color=GOLD if binary else INK,
        )
        strip(g, 326, 972, "实测指缝", f"{gap:.2f}", "mm")
        flag = "同层最浅深度" if depth is not None or not binary else "同层三截面"
        strip(
            g,
            596,
            972,
            flag,
            f"{depth:.2f}" if depth is not None else ("未确认" if binary else "—"),
            "mm" if depth is not None else "",
            TEAL if depth is not None and depth >= 10 else GOLD if binary else INK,
        )
        strip(g, 915, 972, "两内指面受压", pressure, "N" if binary else "")
        strip(g, 1281, 972, "右小腿覆盖", f"{100 * mask.mean():.2f}", "%")
        strip(g, 1598, 972, "头面覆盖点", str(int(self.rays["face"][i])), "点")
        return board


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--aa", type=int, default=2)
    parser.add_argument("--ticks", type=int, nargs="+")
    a = parser.parse_args()
    t = time.perf_counter()
    view = Replay(Z / a.tag, a.aa)
    for idx in a.ticks:
        view.draw(idx).save(Z / "tmp" / f"{a.tag}_{idx}.jpg", quality=95, subsampling=0)
        print(idx, "elapsed", round(time.perf_counter() - t, 2), flush=True)

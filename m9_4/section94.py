"""Read only the compact witnesses. Draw true centre lines, link planes and loads."""

import argparse
import numpy as np
from PIL import Image, ImageDraw
from replay import font
from core94 import Z, read, local, transform
from metrology94 import actual, profile

INK = "#122b42"
MUTED = "#496278"
LIGHT = "#d7e2e8"
BLUE = "#225eaa"
TEAL = "#007d6d"
GOLD = "#cd6805"
WIDTH = 2080
PAD = 42
CELL = 648


def label(g, pt, value, size=24, color=INK, bold=False, anchor="lm"):
    g.text(pt, str(value), font=font(size, bold), anchor=anchor, fill=color)


def contour(T, F, x):
    """Intersect both ruled finger faces with the specified central X plane."""
    m = np.linalg.inv(T) @ F
    m[:3, 3] *= 1000.0
    prof = profile()[:9]
    poly = []
    for d, width, inner, outer in prof:
        edge = []
        for z in (inner, outer):
            v = m[:3, 3] + m[:3, 1] * (-d) + m[:3, 2] * z
            xf = (x - v[0]) / m[0, 0]
            assert abs(xf) < width
            edge.append((v + xf * m[:3, 0])[1:])
        poly.append(edge)
    poly = np.array(poly)
    return np.concatenate([poly[:, 0], poly[::-1, 1]])


def section(T, F, c, depth):
    board = Image.new("RGB", (CELL, 328), "#ffffff")
    g = ImageDraw.Draw(board)
    value = c.get("axial_mm")
    good = not c.get("reason")
    x = c["x_mm"]
    label(g, (18, 26), f"X = {x:+g} mm" if x else "X = 0 mm", 24, MUTED, True)
    if good:
        label(g, (CELL - 21, 26), f"{value:.2f} mm", 28, TEAL if value >= 10 else GOLD, True, "rm")
    else:
        label(g, (CELL - 21, 26), "未确认", 26, GOLD, True, "rm")
    # Both axes at the same scale. The plot origin coincides with the actual tips.
    w, h = CELL - 42, 214
    layer = Image.new("RGB", (w, h), "#f1f6f8")
    p = ImageDraw.Draw(layer)
    x0, y0, scale = 546.0, h / 2, 17.0

    def xy(y, z):
        return (x0 + z * scale, y0 - y * scale)

    for j in range(0, 31, 5):
        u = x0 - scale * j
        p.line((u, 0, u, h), fill=LIGHT, width=1)
        label(g, (21 + u, 294), j, 18, MUTED, False, "mm")
    for f in F:
        p.polygon([xy(*a) for a in contour(T, f, x)], fill="#293e50")
    for v in range(0, h, 11):
        p.line((x0, v, x0, v + 6), fill=TEAL, width=2)
    if good:
        pts = [xy(*e) for e in c["yz_mm"]]
        if len(pts) > 1:
            p.line(pts, fill="#d7740f", width=7, joint="curve")
        u, v = pts[0]
        p.ellipse((u - 8, v - 8, u + 8, v + 8), fill=TEAL, outline="#ffffff", width=2)
    else:
        label(p, (w / 2, h / 2), "该截面无法确认同层穿过", 19, GOLD, True, "mm")
    board.paste(layer, (21, 57))
    label(g, (CELL - 17, 294), "mm", 17, MUTED, False, "rm")
    return board


def contact(T, F, item, index):
    board = Image.new("RGB", (CELL, 246), "#ffffff")
    g = ImageDraw.Draw(board)
    label(g, (17, 24), f"指 {index + 1}   /   内表面法向载荷", 22, INK, True)
    label(g, (CELL - 18, 24), f"{item['N']:.2f} N", 25, BLUE, True, "rm")
    x0, y0 = 287, 211

    def xy(x, d):
        return x0 + 13 * x, y0 - 10 * d

    p = profile()[:5]
    x = np.interp(13, p[:, 0], p[:, 1])
    s = [(d, w) for d, w, *_ in p if d <= 13] + [(13, x)]
    shape = [xy(w, d) for d, w in s] + [xy(-w, d) for d, w in s[::-1]]
    g.polygon(shape, fill="#e4effa", outline="#a6c1d9", width=2)
    for pos in (-8, 0, 8):
        x, y = xy(pos, 0)
        g.line((x, y, x, 80), fill="#adc6dd", width=2)
        label(g, (x, 227), str(pos), 15, MUTED, False, "mm")
    for d in (0, 5, 10):
        x, y = xy(-13, d)
        g.line((x, y, xy(13, d)[0], y), fill="#adc6dd", width=1)
        label(g, (75, y), str(d), 17, MUTED, False, "rm")
    label(g, (19, 66), "深度", 16, MUTED)
    label(g, (410, 227), "X / mm", 15, MUTED)
    if item["rows"]:
        link = np.asarray(item["pad_link_mm"])
        tool = 1000 * local(transform(link * 0.001, F), T)
        for (x, y, z), p, force in zip(tool, link, item["N_each"], strict=True):
            a, b = xy(x, -p[1])
            # A projected point may represent multiple distinct contact stencils.
            r = 2.0 + 6.0 * np.sqrt(force)
            g.ellipse((a - r, b - r, a + r, b + r), fill=BLUE, outline="white", width=1)
    label(g, (548, 126), item["rows"], 31, TEAL, True, "mm")
    label(g, (548, 161), "受压记录", 18, MUTED, False, "mm")
    return board


def history(grip):
    board = Image.new("RGB", (CELL, 246), "#ffffff")
    g = ImageDraw.Draw(board)
    label(g, (20, 25), "同层最浅深度与材料点相对滑移", 22, INK, True)
    for x, title in zip([25, 276, 483], ["时点", "深度 / mm", "最大滑移 / mm"]):
        label(g, (x, 72), title, 18, MUTED)
    for i, (key, title) in enumerate(
        [("close", "闭合完成"), ("proof", "试提结束"), ("before_open", "主动松开前")]
    ):
        event = grip["checkpoints"][key]
        slip = (
            max(event.get("slip_mm", [0.0]))
            if grip["checkpoints"]["close"]["depth_mm"] is not None
            else None
        )
        y = 111 + i * 49
        g.line((22, y - 22, CELL - 22, y - 22), fill=LIGHT, width=1)
        label(g, (25, y), title, 22)
        for a, v in ((276, event["depth_mm"]), (483, slip)):
            label(g, (a, y), f"{v:.2f}" if v is not None else "—", 24, INK, True)
    return board


def draw_case(folder, out, scale=1.0):
    report = read(folder / "metrics.json")
    data = dict(np.load(folder / "witness.npz"))
    height = 230 + 718 * len(report["grips"]) + 60
    board = Image.new("RGB", (WIDTH, height), "#edf3f6")
    g = ImageDraw.Draw(board)
    g.rectangle((0, 0, WIDTH, 128), fill="#102a42")
    label(g, (PAD, 63), "M9.4    /    夹持截面与受压证据", 42, "white", True)
    label(
        g,
        (WIDTH - PAD, 65),
        f"{report['case']['id']}    ·    {folder.name}    /    仿真真值输入",
        26,
        "#acdcd9",
        True,
        "rm",
    )
    label(
        g,
        (PAD, 173),
        "橙线为被料中面，青点为自由边，竖虚线为指尖入口。深度沿指根方向量取，取三个截面的最小值。",
        25,
        MUTED,
    )
    positions = (PAD, 716, 1390)
    for no, entry in enumerate(report["grips"]):
        top = 214 + no * 718
        close = entry["checkpoints"]["close"]
        (i,) = np.flatnonzero(data["tick"] == close["tick"])
        T, F, gap = actual(data["pose"][i], data["com"], data["rest_link"])
        g.rounded_rectangle((PAD, top, WIDTH - PAD, top + 69), radius=12, fill="#d8e8ef")
        title = "首抓" if no == 0 else "重抓"
        label(
            g,
            (63, top + 32),
            f"0{no + 1}    {title}闭合    /    第 {close['tick']} 步",
            26,
            INK,
            True,
        )
        label(g, (884, top + 32), f"实测指缝  {gap:.2f} mm", 25, INK, True)
        text = (
            f"最浅  {close['depth_mm']:.2f} mm" if close["depth_mm"] is not None else "深度未确认"
        )
        label(g, (WIDTH - 65, top + 32), text, 27, TEAL if close["deep"] else GOLD, True, "rm")
        for x, c in zip(positions, close["cuts"], strict=True):
            board.paste(section(T, F, c, close["depth_mm"]), (x, top + 80))
        for n, item in enumerate(close["pads"]):
            board.paste(contact(T, F[n], item, n), (positions[n], top + 421))
        board.paste(history(entry), (positions[2], top + 421))
    label(
        g,
        (PAD, height - 56),
        "蓝点为接触求解记录，圆点越大表示单条记录载荷越高，投影位置可能重合。滑移取闭合时三个固定材料点相对夹指的位移范数最大值。",
        22,
        MUTED,
    )
    if scale != 1.0:
        board = board.resize(tuple(round(v * scale) for v in board.size), Image.Resampling.LANCZOS)
    board.save(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="+")
    for tag in p.parse_args().tags:
        draw_case(Z / tag, Z / tag / "sections.png")

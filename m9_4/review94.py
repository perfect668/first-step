"""Build a local review page and four-row evidence table. Uses only bundled logs."""

import argparse
import csv
import json
from core94 import HERE, FORMAL, read, rows, sha

LABELS = {
    "first": "首抓",
    "second": "重抓",
    "close": "闭合",
    "proof": "试提后",
    "before_open": "松手前",
    "right_calf": "右小腿",
    "other_calf": "左小腿",
    "right_thigh": "右大腿",
    "left_thigh": "左大腿",
    "trunk": "躯干",
    "face": "头面",
}
REASON = {
    "hem outside entrance": "自由边在口外",
    "ambiguous fold": "截面层次不明",
    "non-monotone hem": "被边折返",
    "outside inner faces": "超出内指面",
    "width not spanned": "未跨满指宽",
    "fold back inside jaws": "夹口内折返",
    "outside pad width": "偏出指宽",
    "no clear edge": "无可插入自由边",
    "no continuous short path": "夹提末段无连续解",
    "no collision-free complete chain": "无完整避碰路径",
}


def number(x, places=2):
    return None if x is None else round(float(x), places)


def column(x):
    return "" if x is None else f"{x:.2f}"


def log_rows(p):
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def issue(v, metrics, contacts):
    if v["complete"]:
        return "整轮通过"
    if v["control"]:
        return "正常夹提" if v["tag"] == "b10" else "故意夹空"
    if not v["valid"]:
        return "无效或待复核"
    if not v["stages"]["S0"]["ok"]:
        return "初始覆盖不合格"
    for j, title in enumerate(("首抓", "重抓")):
        if j >= len(v["grips"]):
            msg = (v["status"] or {}).get("reason", "未到达")
            return title + " · " + REASON.get(msg, msg)
        g = v["grips"][j]
        full = metrics["grips"][j]
        if not g["deep"]:
            for k in ("close", "press"):
                cp = full["checkpoints"][k]
                if cp["deep"]:
                    continue
                if cp["reason"]:
                    return title + " · " + REASON.get(cp["reason"], cp["reason"])
                if not cp["pressure_both"]:
                    return title + " · 缺双侧受压"
                return title + " · 夹入不足 10 mm"
        if not g["carried"]:
            for r in contacts:
                if full["checkpoints"]["close"]["tick"] <= int(r["tick"]) < full["open_command"]:
                    if not r["depth_mm"] or r["two_pads"] == "False":
                        reason = REASON.get(r["reason"], r["reason"] or "双侧受压中断")
                        return f"{title} · {reason}（步 {r['tick']}）"
            return title + " · 未持续持被"
        if not g["clear"]:
            return title + " · 未确认脱开"
        name = f"S{1 + j}"
        if name not in v["stages"]:
            return name + " 缺失"
        if not v["stages"][name]["ok"]:
            state = v["stages"][name]
            if state["face_points"]:
                return name + " 头面遮挡"
            calf = state["calf"]
            if (j == 0 and calf > 0.20) or (j == 1 and calf < 0.90):
                return name + (" 掀开不足" if not j else "回盖不足")
            return name + " 其他分区误露超限"
    if not v["withdrawal"]:
        return "未完成撤手"
    if "face covered in motion" in v["issues"]:
        return "运动中遮脸"
    return "未通过，见判定记录"


def record(root, tag):
    directory = root / tag
    v = read(directory / "verdict.json")
    m = read(directory / "metrics.json")
    a = read(directory / "audit.json")
    diag = read(directory / "diagnostics.json")
    contacts = log_rows(directory / "grip.csv") if v["grips"] else []
    reason = issue(v, m, contacts)
    common = dict(
        case=tag,
        source=v["scene"]["id"],
        result=reason,
        complete=v["complete"],
        valid=v["valid"],
        reached_second=v["reached_second"],
        coverage=v["coverage"],
        withdrawal=v["withdrawal"],
        face_ticks=diag["face_ticks"],
        peak_edge_ratio=diag["strain"]["whole_max_ratio"],
        rigid_ok=a["rigid_and_limits"],
        max_speed_ratio=max(a["speed_ratio"]),
        min_margin_rad=min(a["margin_rad"]),
        max_mm=a["task_mm"],
        max_deg=a["task_deg"],
    )
    shots = []
    for stage in ("first", "second"):
        j = int(stage == "second")
        pair = v["ik"].get(stage, {})
        for k in ("candidates", "seven", "eleven"):
            common[stage + "_" + k] = pair.get(k)
        g = v["grips"][j] if j < len(v["grips"]) else {}
        for key in (
            "deep",
            "carried",
            "load_release",
            "clear",
            "close_mm",
            "hold_mm",
            "proof_mm",
            "before_open_mm",
            "minimum_mm",
            "missing_sections",
            "missing_pressure",
            "material_lift_mm",
            "horizontal_mm",
        ):
            common[stage + "_" + key] = g.get(key)
        other = {
            k: None
            for k in (
                "before_slip_mm",
                "proof_slip_mm",
                "max_slip_mm",
                "peak_force_minus_N",
                "peak_force_plus_N",
                "zero_load_ms",
                "lost_at_tick",
                "lost_at_phase",
            )
        }
        if g:
            grip = m["grips"][j]
            cp = grip["checkpoints"]
            t = grip["open_command"]
            band = [r for r in contacts if cp["close"]["tick"] <= int(r["tick"]) < t]
            later = [r for r in contacts if int(r["grip"]) == j + 1 and int(r["tick"]) >= t]
            loss = next((r for r in band if r["two_pads"] == "False" or not r["depth_mm"]), None)
            touch = [
                int(r["tick"]) for r in later if float(r["minus_N"]) > 0 or float(r["plus_N"]) > 0
            ]
            other.update(
                before_slip_mm=max(cp["before_open"].get("slip_mm", []), default=None),
                proof_slip_mm=max(cp["proof"].get("slip_mm", []), default=None),
                max_slip_mm=max(
                    (float(r["max_material_slip_mm"]) for r in band if r["max_material_slip_mm"]),
                    default=None,
                ),
                peak_force_minus_N=max(float(r["minus_N"]) for r in band),
                peak_force_plus_N=max(float(r["plus_N"]) for r in band),
                zero_load_ms=(max(touch, default=t - 1) + 1 - t) * 1000 / 120,
                lost_at_tick=int(loss["tick"]) if loss else None,
                lost_at_phase=loss["phase"] if loss else None,
            )
            for k in ("close", "proof", "before_open"):
                val = cp[k]
                shots.append(
                    dict(
                        stage=j + 1,
                        name=LABELS[k],
                        tick=val["tick"],
                        mm=number(val["depth_mm"]),
                        gap=number(val["gap_mm"]),
                        pressure=[number(p["N"]) for p in val["pads"]],
                        slip=(
                            0.0
                            if k == "close" and val["depth_mm"] is not None
                            else number(max(val.get("slip_mm", []), default=None))
                        ),
                        reason=REASON.get(val["reason"], val["reason"]),
                    )
                )
        common.update({stage + "_" + k: v for k, v in other.items()})
    for key in ("S0", "S1", "S2"):
        h = v["stages"].get(key)
        common[key + "_calf_pct"] = 100 * h["calf"] if h else None
        common[key + "_worst_pct"] = 100 * h["worst_new"] if h else None
    return common, shots


def movie(root, key, tag):
    summary, shots = record(root, tag)
    schedule = log_rows(root / "media" / (key + ".csv"))
    ticks = [int(r["tick"]) for r in schedule]

    def frame(t):
        return ticks.index(t)

    for s in shots:
        s["frame"] = frame(s["tick"])
    events = read(root / tag / "steps.json")["events"]
    states = [
        dict(
            name=x["phase"],
            frame=frame(x["tick"]),
            tick=x["tick"],
            pct=number(summary[x["phase"] + "_calf_pct"]),
        )
        for x in events
        if x["phase"] in ("S0", "S1", "S2")
    ]
    scrutiny = []
    if tag in FORMAL:
        lost = summary["first_lost_at_tick"]
        if lost:
            anchor = next(r for r in log_rows(root / tag / "grip.csv") if int(r["tick"]) == lost)
            assert anchor["command"] == "1"
            ci = next(i for i, tick in enumerate(ticks) if tick >= lost)
            reason = REASON.get(anchor["reason"], anchor["reason"] or "双侧受压中断")
            scrutiny.append(
                dict(
                    name="首次缺失",
                    tick=lost,
                    frame=ci,
                    text=f"步 {lost} · {reason}，两侧受压 {float(anchor['minus_N']):.2f} / {float(anchor['plus_N']):.2f} N。视频定位至步 {ticks[ci]}。",
                )
            )
        for row in log_rows(root / "phase_counts.csv"):
            if row["case"] == tag and row["phase"] in ("place", "open", "outside"):
                name = {"place": "松手前", "open": "张开后", "outside": "撤离后"}[row["phase"]]
                tick = int(row["tick"])
                scrutiny.append(
                    dict(
                        name=name,
                        tick=tick,
                        frame=frame(tick),
                        text=f"首抓{name} · 步 {tick} · 右小腿仍覆盖 {row['count']} / {row['total']} 点",
                        pct=number(row["calf_pct"]),
                    )
                )
    return dict(
        scrutiny=scrutiny,
        media=key,
        case=tag,
        summary=summary,
        shots=shots,
        states=states,
        ticks=ticks,
        title=summary["result"],
    )


def page(root, output, summary_path=None):
    index = read(root / "media/index.json")
    videos = [movie(root, key, tag) for key, tag in index.items()]
    validations = [
        record(root, tag)[0] for tag in FORMAL if (root / tag / "verdict.json").is_file()
    ]
    if len(validations) == 4:
        rows(summary_path or root / "summary.csv", validations)
    data = json.dumps(
        dict(videos=videos, validations=validations), ensure_ascii=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    template = (HERE / "review-template.html").read_text(encoding="utf8")
    assert template.count("@@DATA@@") == 1
    output.write_bytes(template.replace("@@DATA@@", data).encode("utf-8"))


def inventory(root):
    files = {
        p.relative_to(root).as_posix(): sha(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and not p.name.startswith(".") and p != root / "inventory.json"
    }
    data = json.dumps(files, ensure_ascii=False, indent=2) + "\n"
    (root / "inventory.json").write_bytes(data.encode("utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inventory", action="store_true", help="also rebuild the evidence hashes after staging"
    )
    args = parser.parse_args()
    root = HERE / "evidence"
    page(root, HERE / "review.html")
    if args.inventory:
        inventory(root)

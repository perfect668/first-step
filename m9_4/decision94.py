"""Keep reach, geometric capture, friction transport, task and validity separate."""

import argparse
from core94 import Z, read, dump, rows, sha, OBS, WAIT_SECONDS
from verify94 import PROTECTED
import numpy as np


def export_paths(root, d, mesh, plan):
    # All poses, including the post-solve COM frames, are kept. xyz metres, wxyz.
    keep = ("tick", "phase", "j", "closed", "tip", "goal", "pose", "joint", "control", "drive")
    np.savez_compressed(root / "motion.npz", **{k: d[k] for k in keep})
    table = []
    for stage in plan.get("plans", []):
        options = {s["key"]: s for s in stage["options"]}
        for opt in stage["ik"]:
            b = options[opt["candidate"]]
            row = dict(
                stage=stage["stage"],
                candidate=b["key"],
                station=b["index"],
                side=b["side"],
                tilt_deg=b["tilt"],
                aim_mm=b["aim_mm"],
                clearance_mm=b["lower_clearance_mm"],
                reserve_mm=b["swept_reserve_mm"],
                selected=stage.get("choice") == b["key"],
            )
            for key in ("seven", "eleven"):
                a = opt[key]
                index = a["selected_seed"] if a["ok"] else a["closest_seed"]
                trial = a["tries"][index]
                block = a.get("block", {})
                item = dict(
                    ok=a["ok"],
                    seeds=len(a["tries"]),
                    best_seed=index,
                    pre_mm=trial["pre_mm"],
                    pre_deg=trial["pre_deg"],
                    motion_mm=a.get("mm"),
                    motion_deg=a.get("deg"),
                    margin_rad=a.get("margin_rad"),
                    speed_ratio=a.get("speed_ratio"),
                    failure_phase=block.get("phase", ""),
                    reason=block.get("reason", ""),
                    pairs=" | ".join(block.get("pairs", [])),
                )
                row.update({key + "_" + k: v for k, v in item.items()})
            table.append(row)
    if table:
        rows(root / "ik.csv", table)
    return {
        stage: dict(
            candidates=len(group),
            seven=sum(x["seven_ok"] for x in group),
            eleven=sum(x["eleven_ok"] for x in group),
            both=sum(x["seven_ok"] and x["eleven_ok"] for x in group),
        )
        for stage in ("first", "second")
        if (group := [x for x in table if x["stage"] == stage])
    }


def observation_failures(table, state):
    issues = []
    target = table["right_calf"]["fraction"]
    if target > 0.2 if state == "S1" else target < 0.9:
        issues.append(state + " right calf")
    if table["face"]["covered"]:
        issues.append(state + " face")
    for k in PROTECTED:
        if table[k]["exposed"] is None or table[k]["exposed"] > 0.10:
            issues.append(state + " new exposure " + k)
    return issues


def endpoint_test(d, mesh):
    # Same free material interval for the deliberate miss and its positive control.
    a, b, c, e = [np.flatnonzero(d["phase"] == s)[-1] for s in ("close", "proof", "hold", "out")]
    indices = mesh["near"][43:45]
    pos = d["q"][:, indices].astype(float)
    delta = (pos - pos[a]) * 1000
    return dict(
        edge=indices,
        proof_mm=delta[b].mean(0),
        hold_mm=delta[c].mean(0),
        out_mm=delta[e].mean(0),
        peak_abs_z_mm=abs(delta[a : c + 1, :, 2]).max(),
        tip_lift_mm=(d["tip"][b, 2, 3] - d["tip"][a, 2, 3]) * 1000,
    )


def decide(root):
    d = dict(np.load(root / "raw.npz"))
    m = dict(np.load(root / "mesh.npz"))
    report = read(root / "metrics.json")
    diag = read(root / "diagnostics.json")
    audit = read(root / "audit.json")
    steps = read(root / "steps.json")
    plan = read(root / "plan.json") if (root / "plan.json").exists() else {}
    state = report["coverage"]
    grips = report["grips"]
    limit_ok = bool(audit["rigid_and_limits"])
    ik = export_paths(root, d, m, plan)
    assert np.isin(d["closed"], [0, 1]).all()
    assert np.all(d["drive"][d["closed"] == 1] == -10.0)
    assert np.max(np.abs(d["drive"])) <= 10.0
    assert steps["input"] == OBS and steps["free_cloth"] == len(m["rest"]) and not len(m["pinned"])
    assert steps.get("checked_free_targets", steps["steps"]) == steps["steps"]
    assert len(d["tick"]) == steps["steps"] - WAIT_SECONDS * steps["hz"] + 1
    assert np.all(np.diff(d["tick"]) == 1)
    if (root / "drop.npz").exists():
        drop = np.load(root / "drop.npz")
        np.testing.assert_array_equal(drop["q"][0], m["rest"])
        np.testing.assert_array_equal(drop["q"][-1], d["q"][0])
    for item in plan.get("plans", []):
        label = "S1" if item["stage"] == "second" else "S0"
        assert item["observation_tick"] == d["tick"][d["phase"] == label][-1]
    control = root.name in ("b10", "b11")
    issues = observation_failures(state["S0"], "S0")
    if not limit_ok:
        issues.append("rigid collision or motion tolerance")
    flags = []
    for h in audit["intersections"]:
        if h["kind"] in ("arm_shell", "pad_shell"):
            flags.append(h)
    for name, info in diag["support"].items():
        if info["inside_frames"] > 0:
            flags.append(dict(kind="blanket crossing", part=name, **{"detail": info}))
    # A flag asks for review. A single intersecting triangle is not a task failure.
    review = read(root / "review.json") if (root / "review.json").exists() else {}
    validity = limit_ok and (not flags or review.get("valid") is True)
    if not validity and flags:
        issues.append("geometry validity review pending or invalid")
    for j in range(1 if control else 2):
        if j >= len(grips):
            issues.append("grip " + str(j + 1) + " not reached")
            break
        g = grips[j]
        if not g["deep"]:
            issues.append("grip " + str(j + 1) + " unconfirmed or shallow")
        if not g["carried"]:
            issues.append("grip " + str(j + 1) + " lost continuous hold")
        if not g["tool_opened_and_clear"]:
            issues.append("grip " + str(j + 1) + " release not verified")
        name = f"S{j + 1}"
        if not control:
            if name in state:
                issues.extend(observation_failures(state[name], name))
            else:
                issues.append(name + " missing")
    if diag["face_ticks"] and not any("face" in x for x in issues):
        issues.append("face covered in motion")
    if plan.get("termination") and plan["termination"]["status"] != "completed":
        issues.append(plan["termination"]["status"])
    end_phases = [event["phase"] for event in steps["events"]]
    withdrawal_ok = bool(
        "outside" in end_phases
        and "re_park" in end_phases
        and end_phases[-1] == "S2"
        and d["closed"][-1] == 0
        and np.max(np.abs(d["j"][0] - d["j"][-1])) < 1.0e-7
    )
    if not withdrawal_ok and not control:
        issues.append("incomplete withdrawal")
    success = bool(
        not issues
        and validity
        and report["coverage_ok"]
        and len(grips) == 2
        and all(g["deep"] and g["released_with_load"] for g in grips)
    )
    short = []
    for g in grips:
        cp = g["checkpoints"]
        short.append(
            dict(
                deep=g["deep"],
                carried=g["carried"],
                load_release=g["released_with_load"],
                clear=g["tool_opened_and_clear"],
                close_mm=cp["close"]["depth_mm"],
                hold_mm=cp["press"]["depth_mm"],
                proof_mm=cp["proof"]["depth_mm"],
                before_open_mm=cp["before_open"]["depth_mm"],
                minimum_mm=g["min_confirmed_mm"],
                missing_sections=g["missing_sections"],
                missing_pressure=g["missing_bilateral"],
                material_lift_mm=g["material_lift_mm"],
                horizontal_mm=g["material_transport_xy_mm"],
            )
        )
    stats = {
        s: dict(
            calf=v["right_calf"]["fraction"],
            face_points=v["face"]["covered"],
            worst_new=max(v[k]["exposed"] for k in PROTECTED),
            ok=report["passes"][s],
        )
        for s, v in state.items()
    }
    summary = dict(
        scene=report["case"],
        tag=root.name,
        input=OBS,
        control=control,
        endpoint_probe=endpoint_test(d, m) if control else None,
        clock_steps=steps["steps"],
        observed_frames=len(d["tick"]),
        free=steps["free_cloth"],
        status=plan.get("termination"),
        ik=ik,
        grips=short,
        stages=stats,
        reached_second=len(grips) >= 2,
        coverage=report["coverage_ok"],
        issues=issues,
        flags=flags,
        valid=bool(validity),
        withdrawal=withdrawal_ok,
        complete=success,
    )
    dump(root / "verdict.json", summary)
    print(root.name, "complete", success, "issues", issues, "flags", flags, "ik", ik, flush=True)
    files = [
        "scene.json",
        "config.json",
        "mesh.npz",
        "raw.npz",
        "drop.npz",
        "interactions.npz",
        "steps.json",
        "plan.json",
        "audit.npz",
        "audit.json",
        "grip.csv",
        "ik.csv",
        "motion.npz",
        "metrics.json",
        "witness.npz",
        "diagnostics.json",
        "verdict.json",
        "support_checks.npz",
        "support.json",
        "strain.npz",
        "rays.npz",
        "review.json",
    ]
    files += sorted(x.name for x in root.glob("contact-*.npz"))
    dump(
        root / "raw_manifest.json",
        dict(root=str(root), sha256={p: sha(root / p) for p in files if (root / p).exists()}),
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="+")
    for case in p.parse_args().tags:
        decide(Z / case)

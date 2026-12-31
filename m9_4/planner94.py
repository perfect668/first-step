"""Observed shape -> swept edge options -> short IK -> arrival -> complete motion."""

from dataclasses import replace
import numpy as np
from motion import bend
from edge94 import Candidate, Clearance, edge_local
from ik94 import FIXED, MM_TOL, DEG_TOL
from path94 import Blocked
from route94 import grasp_trial, check, quality, approach, transit

# Elbow and support guesses, not commands or recorded joint sequences.
FAR = np.r_[bend(-0.37, 0.63, lean=0.24, yaw=0.56), [1.6, 0.51, -1.0, 1.1, 1.4, 0.2, -0.49]]
HIGH = np.r_[bend(-0.22, 0.69, lean=0.24, yaw=0.75), [2.0, 0.7, -1.35, 0.93, 0.55, 0.53, 1.05]]
SIDE = np.array([-1.17, 0.47, -1.14, 0.13, -0.24, 1.5, 1.27, 1.01, -1.64, -0.82, -0.93])
SUP = np.r_[bend(-0.45, 0.45, yaw=0.10), [1.3, 0.8, -0.1, 1.6, -0.52, -0.12, 0.51]]
WRAP = np.array([-0.16, -0.68, -0.43, 1.52, 1.65, 0.91, -2.61, 1.23, 2.17, -0.99, 0.93])


def proposals(q, mesh, cfg, second, rule):
    """Screen physical room before solving IK. All distances below are SI."""
    test = Clearance(cfg, q, mesh)
    source = []
    rejected = []
    if second:
        options = [("near", i) for i in range(27, 60)] + [("foot", i) for i in range(30)]
    else:
        options = [("near", i) for i in range(42, 52)]
    for side, i in options:
        g, anchor = edge_local(q, mesh, side, i)
        x, y, z = g.p
        if g.span < 0.020 or g.confidence < 0.6:
            rejected.append(dict(side=side, index=i, reason="insufficient exposed width"))
            continue
        if second and (x < -0.06 or y > 0.30 or x > 0.84 or z < 0.65 or g.inward[2] > 0.78):
            rejected.append(dict(side=side, index=i, reason="outside recovery work volume"))
            continue
        if second:
            if side == "near" and i >= 47:
                angles = [-24.0, -27.0, -30.0, -33.0, -21.0]
            elif side == "near":
                angles = [22.0, 26.0, 16.0, 0.0]
            else:
                angles = [-22.0, -14.0, 0.0, -30.0]
        else:
            angles = [-18.0, -22.0, -26.0, -30.0]
        for tilt in angles:
            b = Candidate(replace(g), side, i, anchor, tilt, -1, rule["aim"], 0.0, "")
            test.sweep(b)
            if not second and b.reserve <= 0 and b.blocked_by == "bed":
                # One geometric alternative for short overhang at the mattress.
                # Neither the commanded opening nor the success threshold changes.
                rejected.append(b.log())
                b = test.sweep(replace(b, grasp=replace(g), aim=rule["tight_aim"]))
            if b.reserve <= 0:
                rejected.append(b.log())
                continue
            source.append(b)
            if (
                second
                and side == "near"
                and i in (48, 49, 50, 51)
                and tilt in (-24.0, -30.0, -33.0)
            ):
                # A small in-plane turn can take a bent wrist off its self-collision limit.
                for angle in (7.0, 12.0):
                    # A yawed straight hem loses X*tan(yaw) at the shallow end.
                    # When this exceeds the 1 mm projection allowance, recenter
                    # that endpoint. Keep the original pose only if room is tight.
                    offset = 0.008 * np.tan(np.deg2rad(abs(angle)))
                    turned = replace(b, grasp=replace(g), swivel=angle, pre=0.045)
                    if offset > 0.001:
                        deeper = test.sweep(replace(turned, grasp=replace(g), aim=b.aim + offset))
                        if deeper.reserve > 0:
                            source.append(deeper)
                            continue
                        rejected.append(deeper.log())
                    variant = test.sweep(turned)
                    (source if variant.reserve > 0 else rejected).append(
                        variant if variant.reserve > 0 else variant.log()
                    )
    return source, rejected


def priority(b, second):
    # Prefer the material station that holds the loose foot flap. Enough
    # room, an uncurled length and a modest wrist tilt improve the ranking.
    if second:
        dist = abs(b.index - 49) if b.side == "near" else 3.0 + 0.1 * b.index
        angle = abs(b.tilt + 24.0) if b.side == "foot" or b.index >= 47 else abs(b.tilt - 22.0)
        direction = np.array([0.91, -0.24, -0.34])
        spatial = 0.40 * np.linalg.norm(b.goal()[:3, 2] - direction)
    else:
        dist = abs(b.index - 47)
        angle = abs(b.tilt + 18.0)
        spatial = 0.12 * abs(b.grasp.p[0] - 0.616) / 0.03 + 0.6 * float(b.aim < 0.018)
    return (
        dist
        + 0.07 * angle
        + spatial
        + 0.4 * (1.0 - b.grasp.confidence)
        + (0.55 + 0.018 * abs(b.swivel) if b.swivel else 0.0)
        + 0.28 * max(0.0, 1.0 - b.reserve / 0.003)
    )


def shortlist(source, second):
    ordered = sorted(source, key=lambda b: priority(b, second))
    # At least one alternative station per accessible boundary before taking
    # more variants of the same local pose. No scene labels are used.
    first, extra, seen = [], [], set()
    for b in ordered:
        key = b.side, b.index
        (extra if key in seen else first).append(b)
        seen.add(key)
    chosen = first[:4] + [b for b in extra if not b.swivel][: (8 if second else 3)]
    if second:
        variants = [b for b in extra if b.swivel and b.index in (49, 50)]
        chosen += variants[:8]
        other = [b for b in variants if b.tilt == -33 and b.index == 49]
        chosen += [b for b in other if not any(c.key == b.key for c in chosen)]
        for side in ("near", "foot"):
            same = [b for b in first if b.side == side]
            if same and all(b.side != side for b in chosen):
                chosen.append(same[0])
    return sorted(chosen, key=lambda b: priority(b, second))


def seeds(rule, cur, second):
    if second:
        return [FAR, WRAP, cur, HIGH, SUP]
    return [
        np.array(rule["guide"]),
        SIDE,
        cur,
        np.r_[
            bend(-1.08, 0.73, lean=-0.28, yaw=0.03), [0.02, 1.0, 0.92, 1.39, -1.13, -0.63, -0.80]
        ],
        SUP,
    ]


def attempt(r, b, fixed, second, starts):
    prefix = "re_" if second else ""
    pre = b.pregrasp()
    log = dict(mode=7 if fixed else 11, candidate=b.key, ok=False, tries=[])
    closest = None
    # The seed order, tolerances, budgets and FK/CAD checks are identical.
    for n, seed in enumerate(starts):
        j, mm, deg, count = r.ik.solve(pre, seed, fixed, reg=0.004, steps=40 if second else 65)
        item = dict(seed=n, nfev=count, pre_mm=mm, pre_deg=deg, pre_j=j)
        log["tries"].append(item)
        try:
            if mm > MM_TOL or deg > DEG_TOL:
                limited = np.flatnonzero(np.minimum(j - r.ik.lo, r.ik.hi - j) < 0.0005)
                reason = "pre IK with active limits" if len(limited) else "pre IK residual"
                raise Blocked(prefix + "pre", reason, active=limited, mm=mm, deg=deg)
            if fixed:
                np.testing.assert_allclose(j[:4], FIXED, atol=1.0e-9)
            path = grasp_trial(r.ik, r.hz, j, b, second, fixed)
            check("short", path, r.audit, r.q, r.m, b, prefix)
            if fixed:
                assert all(np.max(abs(p.j[:, :4] - FIXED)) < 1.0e-9 for p in path.parts)
            item["short"] = quality(path)
            log.update(ok=True, selected_seed=n, **item["short"])
            return log, path
        except Blocked as failure:
            item["block"] = failure.info
            # Prefer a reached terminal segment to a smaller pre-grasp residual.
            phase = failure.info["phase"].removeprefix(prefix)
            cost = (
                -["pre", "insert", "close", "press", "lift", "proof"].index(phase),
                max(mm / MM_TOL, deg / DEG_TOL),
            )
            if closest is None or cost < closest[0]:
                closest = (cost, n)
    log.update(closest_seed=closest[1], block=log["tries"][closest[1]]["block"])
    return log, None


def choose(r, rule, second, journal):
    source, blocked = proposals(r.q.astype(float), r.m, r.c, second, rule)
    chosen = shortlist(source, second)
    journal.update(
        observation_tick=int(r.rig.tick),
        geometric=len(source),
        rejected=blocked,
        eligible=[b.log() for b in source],
        options=[b.log() for b in chosen],
        ik=[],
        chains=[],
    )
    prefix = "re_" if second else ""
    starts = seeds(rule, r.j, second)
    available = []
    for b in chosen:
        fixed, _ = attempt(r, b, True, second, starts)
        mobile, path = attempt(r, b, False, second, starts)
        journal["ik"].append(dict(candidate=b.key, seven=fixed, eleven=mobile))
        if path is None:
            continue
        score = (
            priority(b, second)
            + 0.02 * mobile["travel_rad"]
            - min(0.1, mobile["margin_rad"])
            + 0.03 * mobile["speed_ratio"]
        )
        available.append((score, b, path))
    if not available:
        raise Blocked(
            prefix + "selection", "no continuous short path" if chosen else "no clear edge"
        )
    for score, b, path in sorted(available, key=lambda x: x[0]):
        chain = dict(candidate=b.key, score=score, ok=False, ingress=[])
        journal["chains"].append(chain)
        try:
            for mid in [rule["mid"], None] if second else [None]:
                try:
                    init = approach(r.ik, r.hz, r.j, path.start, b, second, mid)
                    check("ingress", init, r.audit, r.q, r.m, b, prefix)
                    chain["ingress"].append(dict(ok=True, mid=mid, **quality(init)))
                    break
                except Blocked as failure:
                    chain["ingress"].append(dict(ok=False, mid=mid, block=failure.info))
            else:
                raise Blocked(prefix + "approach", "no safe arrival")
            # The short overhang can force a smaller geometric reserve at
            # insertion. Release earlier on that route, still in motion.
            use_short = not second and "tight_route" in rule and b.aim == rule["tight_aim"]
            chain["route"] = "tight_route" if use_short else "route"
            more = transit(path, b, second, rule[chain["route"]])
            check("transit", more, r.audit, r.q, r.m, b, prefix)
            chain.update(ok=True, transport=quality(more))
            journal["choice"] = b.key
            return init, path, b
        except Blocked as failure:
            chain["block"] = failure.info
    raise Blocked(prefix + "selection", "no collision-free complete chain")

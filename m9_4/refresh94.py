"""One pre-insertion position check on the live second hem, with the jaws released."""

from dataclasses import replace
import numpy as np
from edge94 import edge_local, Clearance
from route94 import check, grasp_trial, quality, transit
from path94 import Blocked


def confirm_edge(r, original, b, rule, search):
    assert r.closed == 0 and np.allclose(original.start, r.j, atol=1.0e-9)
    q = r.q.astype(float)
    latest, anchor = edge_local(q, r.m, b.side, b.index)
    np.testing.assert_array_equal(anchor, b.anchor)
    delta = (latest.p - b.grasp.p) @ b.goal()[:3, :3]
    # Changes along the free edge are less important than normal and
    # insertion errors. This is one position observation, not force feedback.
    significant = np.linalg.norm(delta[1:]) > 0.0025 or abs(delta[0]) > 0.008
    log = dict(
        tick=r.rig.tick,
        delta_tool_mm=delta * 1000,
        new_p_m=latest.p,
        significant=bool(significant),
        applied=False,
    )
    search["pre_insert"] = log
    original_ok = True
    try:
        check("short", original, r.audit, r.q, r.m, b, "re_")
    except Blocked as e:
        original_ok = False
        log["original_obstruction"] = e.info
    if not significant and original_ok:
        return original, b
    # Retain the same material station and orientation selected by the
    # paired S1 solver, then translate to compensate drift. No new approach
    # is played. The interpolant starts at the actual joint configuration.
    # Dampen the offset to preserve clearance to adjacent folds. The
    # two observations have equal weight. No per-scene parameters.
    center = 0.5 * (latest.p + b.grasp.p)
    fresh = replace(
        b, grasp=replace(b.grasp, p=center, span=latest.span, confidence=latest.confidence)
    )
    test = Clearance(r.c, q, r.m)
    test.sweep(fresh)
    log["updated"] = fresh.log()
    try:
        if fresh.reserve <= 0 or latest.span < 0.020 or latest.confidence < 0.6:
            raise Blocked("re_insert", "no room for shifted target", by=fresh.blocked_by)
        path = grasp_trial(r.ik, r.hz, r.j, fresh, True, False)
        check("short", path, r.audit, r.q, r.m, fresh, "re_")
        log["terminal"] = quality(path)
        more = transit(path, fresh, True, rule["route"])
        check("transit", more, r.audit, r.q, r.m, fresh, "re_")
        log.update(applied=True, transport=quality(more))
        return path, fresh
    except Blocked as e:
        log["block"] = e.info
        if original_ok:
            return original, b
        search["unexecuted_choice"] = search.pop("choice")
        raise Blocked("re_insert", "both observed paths blocked") from e

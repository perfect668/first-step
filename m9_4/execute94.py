"""One live world. Record planning failures and preserve prior directories."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import re
from core94 import HERE, FORMAL, OBS, read, dump, sha
from run94 import Run
from planner94 import choose, Blocked
from observe94 import pickup
from refresh94 import confirm_edge


def frozen():
    record = read(HERE / "freeze.json")
    for name, digest in record["files"].items():
        if sha(HERE / name) != digest:
            raise RuntimeError("mismatched frozen source " + name)
    return sha(HERE / "freeze.json")


def run(tag, case, dev_rule=None):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", tag):
        raise ValueError(tag)
    formal = case in FORMAL
    if formal:
        if dev_rule is not None or tag != case:
            raise ValueError("formal validation requires default rule and matching tag")
        checksum = frozen()
    else:
        if not case.startswith("tr") or tag in FORMAL:
            raise ValueError("development uses train records only")
        checksum = None
    cfg_path = dev_rule or HERE / "rule94.json"
    rule = read(cfg_path)
    log = dict(
        tag=tag,
        case=case,
        input=OBS,
        selected=[],
        plans=[],
        rule=rule,
        freeze_sha256=checksum,
        utc=datetime.now(timezone.utc).isoformat(),
        config_sha256=sha(cfg_path),
        termination=None,
    )
    print("start", tag, case, OBS, log["utc"], log["config_sha256"], flush=True)
    # Run refuses an existing directory. S0 and S1 come only from e.step().
    r = Run(tag, case)
    dump(r.out / "plan.json", log)
    try:
        r.wait("S0")
        for second in (False, True):
            key = "second" if second else "first"
            search = dict(stage=key)
            log["plans"].append(search)
            entry = rule[key]
            if not second:
                entry, observed = pickup(r.c, r.q, r.m, rule)
                search.update(observed)
            init, path, b = choose(r, entry, second, search)
            assert search["observation_tick"] == r.rig.tick
            r.play(init)
            if second:
                path, b = confirm_edge(r, path, b, entry, search)
                assert search["pre_insert"]["tick"] == r.rig.tick
            log["selected"].append(b.log())
            print(key, b.key, "reserve mm", round(b.reserve * 1000, 2), flush=True)
            dump(r.out / "plan.json", log)
            r.play(path)
            r.wait("S2" if second else "S1")
        log["termination"] = dict(status="completed", tick=r.rig.tick)
    except Blocked as fail:
        log["termination"] = dict(status="no path", tick=r.rig.tick, **fail.info)
        print("planning stopped", fail, flush=True)
    except Exception as fail:
        log["termination"] = dict(status="exception", tick=r.rig.tick, problem=repr(fail))
        raise
    finally:
        dump(r.out / "plan.json", log)
        r.save()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", help="trNN or va00 through va03")
    p.add_argument("--tag", help="unique train run name, default is the scene ID")
    p.add_argument("--dev-rule", type=Path, help="train split only")
    a = p.parse_args()
    run(a.tag or a.case, a.case, a.dev_rule)

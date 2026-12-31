"""Select a fixed geometric route from the live near hem in bed coordinates."""

import numpy as np


def pickup(cfg, q, mesh, rules):
    # Four samples spanning 9 cm in material coordinates around the planned calf-side pick station.
    # Median height suppresses individual triangle undulations. No episode ID,
    # seed, validation labels or history of successful states enters this rule.
    p = q[mesh["near"][46:50]].astype(float)
    sag = cfg["bed"]["top"] - np.median(p[:, 2])
    long = "low_hem" in rules and sag > rules["drop_switch_m"]
    key = "low_hem" if long else "first"
    return rules[key], dict(setting=key, sag_mm=1000 * sag, observed_m=p)

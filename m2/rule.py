"""24 Hz feedback policy. Angles use table yaw in radians, distances are metres."""
from dataclasses import dataclass, replace
import numpy as np


@dataclass(frozen=True)
class Observation:
    points: np.ndarray
    tip: np.ndarray
    gap: float
    joints: np.ndarray
    ids: np.ndarray
    local: np.ndarray


@dataclass(frozen=True)
class State:
    stage: str = "approach"
    elapsed: int = 0
    yaw_pick: float = 0.
    yaw_drop: float = 0.
    z_pick: float = 0.


@dataclass(frozen=True)
class Action:
    delta: np.ndarray
    dyaw: float
    gap: float
    event: str
    phase: str
    next_state: State


def heading(edge):
    return float(np.arctan2(edge[1], edge[0]))


def wrap(rad):
    return float(np.arctan2(np.sin(rad), np.cos(rad)))


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, s, 0], [s, -c, 0], [0., 0., -1.]])


def smooth(t):
    return t*t*(3-2*t)


def fraction(old, new):
    return (new-old)/max(1.-old, 1.e-12)


def clip_norm(v, bound):
    return v*min(1., bound/max(1.e-12, np.linalg.norm(v)))


def grasp_pose(points):
    a = points[0].astype(float)
    edge = points[22]-a
    return a+edge, heading(points[44]-a)


def propose(obs, state, cfg, scene):
    """Return one incremental command and the state for the next call. No engine writes."""
    if obs.joints.shape != (7,) or not np.isfinite(obs.joints).all():
        raise ValueError("invalid arm state")
    a, b = obs.points[[0, 483]].astype(float)
    p, yaw = obs.tip[:3, 3], heading(obs.tip[:3, 0])
    stage, k = state.stage, state.elapsed
    steps = cfg["steps"]
    n = steps.get(stage, 1)
    u, v = k/n, (k+1)/n
    f = fraction(smooth(u), smooth(v))
    nxt = replace(state, elapsed=k+1)
    order = ["approach","close","arc","align","open","withdraw","settle"]
    if k+1 == n and stage != "settle":
        nxt = replace(state, stage=order[order.index(stage)+1], elapsed=0)
    delta = np.zeros(3)
    dyaw, gap, event, phase = 0., obs.gap, "", stage
    if stage in ("approach","close"):
        target, ori = grasp_pose(obs.points)
        delta = (target-p)*f
        dyaw = wrap(ori-yaw)*f
        if stage == "close":
            gap += (scene["jaw_closed_m"]-gap)*f
            if k+1 == n:
                event = "bind"
                nxt = replace(nxt, yaw_pick=ori, yaw_drop=heading(obs.points[481]-b), z_pick=a[2])
    elif stage in ("arc","align"):
        ids = np.flatnonzero(obs.ids == 0)
        if not len(ids):
            raise ValueError("A was lost before release")
        local_a = obs.local[ids[0]]
        if stage == "arc":
            t0, t1 = np.pi*smooth(u), np.pi*smooth(v)
            old, new = (1-np.cos(t0))*.5, (1-np.cos(t1))*.5
            gain = fraction(old, new)
            height = (1-new)*state.z_pick + new*cfg["release_height_m"] + cfg["arc_height_m"]*np.sin(t1)
            desired = state.yaw_pick + wrap(state.yaw_drop-state.yaw_pick)*new
            phase = "lift" if new < .12 else "carry" if new < .88 else "lower"
        else:
            gain, height, desired = 1., cfg["release_height_m"], state.yaw_drop
        dyaw = np.clip(wrap(desired-yaw), -cfg["max_turn_rad"], cfg["max_turn_rad"])
        # Track A, not the gripper centre. The local offset turns with the wrist.
        goal_a = a+(b-a)*gain
        goal_a[2] = height
        delta = goal_a - rotation(yaw+dyaw) @ local_a - p
    elif stage == "open":
        if k == 0:
            event = "release"
        gap += (scene["jaw_open_m"]-gap)*f
    elif stage == "withdraw":
        delta[2] = (cfg["withdraw_m"]-p[2])*f
    elif stage != "settle":
        raise ValueError(stage)
    return Action(clip_norm(delta, cfg["max_step_m"]), float(dyaw), float(gap), event, phase, nxt)

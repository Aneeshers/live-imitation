"""Command limits shared by the actor (authoritative) and the learner's chunk filter (same arithmetic)."""
import numpy as np


def per_arm(joint, jaw, D):
    return np.tile([joint] * 6 + [jaw], D // 7).astype(float)


def far_outside(actions, bounds):
    tol = per_arm(.5, .01, bounds.shape[0])
    return (actions < bounds[:, 0] - tol) | (actions > bounds[:, 1] + tol) | ~np.isfinite(actions)


def constrain(actions, start, bounds, step):
    """Clip each target to the joint bounds and to at most `step` from the previous target."""
    out, prev = [], np.asarray(start, float)
    for a in actions:
        prev = np.clip(np.clip(np.clip(a, bounds[:, 0], bounds[:, 1]), prev - step, prev + step), bounds[:, 0], bounds[:, 1])
        out.append(prev)
    return np.array(out)


def acceleration_ratio(commands, start, velocity, rate, limits):
    """max over steps and joints of |nominal target acceleration| / limit."""
    v = np.diff(np.vstack([start, commands]), axis=0) * rate
    a = np.diff(np.vstack([velocity, v]), axis=0) * rate
    return float(np.max(np.abs(a) / limits))


def pick(candidates, start, velocity, bounds, step, rate, limits):
    """First candidate (K, E, D) that is within bounds and passes the acceleration check after `constrain`; else the
    least violating one (the actor will reject it)."""
    worst = []
    for c in candidates:
        if far_outside(c, bounds).any():
            worst.append(np.inf)
            continue
        r = acceleration_ratio(constrain(c, start, bounds, step), start, velocity, rate, limits)
        if r <= 1 + 1e-6:
            return c, r
        worst.append(r)
    i = int(np.argmin(worst))
    return candidates[i], worst[i]

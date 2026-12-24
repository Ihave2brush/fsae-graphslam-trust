"""Prefix-only solver inputs. Truth and visibility stay in this evaluator."""

import numpy as np

from .lookahead import reliable_range
from .observations import prefix
from .simulation import errors, rms
from .trust_plan import PLAN

DISTANCE_BASIS = "euclidean_truth_m"


def rate(values):
    valid = [x for x in values if x is not None]
    return float(np.mean(valid)) if valid else None


def distances(history, opts):
    result = reliable_range(history, opts["tolerance"], opts["confirm"])
    result["legacy_confirmed_m"] = result["confirmed_m"]  # Same range, zero for unconfirmed.
    if not result["confirmed"]:
        result.update(start=None, confirmed_m=None)
    return result


def opportunity(sample, frame):
    """Use the generator's geometric FOV before dropout, noise and ID swaps."""
    raw = sample.raw
    poses, cones = sample.truth
    return raw.cone[raw.pose == frame], np.linalg.norm(cones - poses[frame, :2], axis=1)


def visibility_visits(raw):
    """Index continuous visibility per physical cone, including unscheduled frames."""
    visible = np.zeros((len(raw.time_s), raw.count), dtype=bool)
    visible[raw.pose, raw.cone] = True
    starts = visible.copy()
    starts[1:] &= ~visible[:-1]
    return np.cumsum(starts, axis=0) - 1


def bands(visible, distance):
    # The generator already enforces the inclusive sensor limits [1.5, 20].
    index = np.searchsorted([5, 10, 15], distance[visible], side="right")
    return {key: visible[index == i] for i, key in enumerate(("1.5", "5", "10", "15"))}


def evaluate(sample, fit, *, timeline=True):
    """fit receives only the current Dataset and returns (state or None, diagnostics)."""
    raw, t, g = sample.raw, sample.truth, sample.geometry
    opts = PLAN["look"]
    last = len(raw.time_s) - 1
    frames = sorted(set(range(0, last + 1, opts["stride"])) | {last}) if timeline else [last]
    visits = visibility_visits(raw)
    histories = {}
    rows = []
    for idx, f in enumerate(frames):
        u = prefix(sample.view, f + 1)
        visible, distance = opportunity(sample, f)
        err = np.full(raw.count, np.inf)
        counts = np.zeros(raw.count, dtype=int)
        row = dict(frame=f, phase=str(g.phase[f]), reason="timeline" if f == 0 else "empty")
        if u is not None:
            d = u.data
            counts[u.landmarks] = np.bincount(d.cone, minlength=d.count)
            x, info = fit(d)
            row.update(info)
            if x is not None:
                pos, yaw, m = errors(d, x, (t[0][: f + 1], t[1][u.landmarks]))
                err[u.landmarks] = m
                row.update(position=rms(pos[1:]), heading=rms(yaw[1:]), map=rms(m))
                if f == last:
                    row.update(end=float(pos[-1]), state=x.tolist())
        groups = {
            "all": visible,
            **bands(visible, distance),
            "unseen": visible[counts[visible] == 0],
            "single": visible[counts[visible] == 1],
            "repeat": visible[counts[visible] >= 2],
        }
        row["groups"] = {}
        for key, ids in groups.items():
            valid = err[ids][np.isfinite(err[ids])]
            row["groups"][key] = dict(
                n=len(ids),
                estimated=len(valid),
                fraction=len(valid) / len(ids) if len(ids) else None,
                rmse=rms(valid) if len(valid) else None,
            )
        for j in visible:
            # Separate visits at a physical landmark without giving it a new map ID.
            visit = int(visits[f, j])
            histories.setdefault((int(j), visit), [None] * len(frames))[idx] = (
                float(distance[j]),
                float(err[j]),
            )
        rows.append(row)
    result = {"distance_basis": DISTANCE_BASIS, "full": rows[-1]}
    if not timeline:
        return result
    cones = [
        dict(
            id=int(g.original[j]),
            visit=v,
            opportunities=sum(x is not None for x in h),
            **distances(h, opts),
        )
        for (j, v), h in histories.items()
    ]
    # The main denominator counts a physical cone once, at its first opportunity.
    first = {}
    later = []
    for c in cones:
        if c["id"] in first:
            later.append(c)
        else:
            first[c["id"]] = c
    good = [c for c in first.values() if c["confirmed"]]
    result.update(
        frames=rows[:-1],
        cones=cones,
        scheduled=len(rows),
        failed=sum("position" not in r for r in rows),
        numerical_failed=sum(r["reason"] in ("limit", "singular") for r in rows),
        attempted=sum(r["reason"] not in ("timeline", "empty") for r in rows),
        success=rate(c["confirmed"] for c in first.values()),
        physical_count=len(first),
        revisit_count=len(later),
        revisit_success=rate(c["confirmed"] for c in later),
        relapse=rate(c["relapse"] for c in good),
        loss=rate(c["loss"] for c in good),
    )
    for key in ("start", "confirmed_m"):
        result[key] = float(np.median([c[key] for c in good])) if good else None
    if raw.dataset_id.startswith(("T3-", "T4-")):
        seen = np.flatnonzero(g.orange[raw.cone] & (visits[raw.pose, raw.cone] > 0))
        if len(seen):
            cut = int(raw.pose[seen[0]])
            u = prefix(sample.view, cut)
            before = dict(frames=cut, reason="empty")
            if u is not None:
                x, info = fit(u.data)
                before.update(info)
                if x is not None:
                    pos, yaw, m = errors(u.data, x, (t[0][:cut], t[1][u.landmarks]))
                    before.update(position=rms(pos[1:]), heading=rms(yaw[1:]), map=rms(m))
            result["before"] = before
    return result

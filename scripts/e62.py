"""Gate-only paired experiments and first-contact contamination diagnostics."""

import sys
from pathlib import Path

import numpy as np
from e6 import C, execute, inject, jobs, panel, solve

from fsae_graphslam.gate import gate, references


def streak(d, flag):
    last = np.full(d.count, -2)
    run = np.zeros(d.count, int)
    longest = 0
    for k in np.flatnonzero(flag):
        i, j = d.pose[k], d.cone[k]
        run[j] = run[j] + 1 if last[j] == i - 1 else 1
        last[j] = i
        longest = max(longest, run[j])
    return longest


def experiment(args):
    i, seed, reset = args
    data = panel(i, seed)
    _, t, _, v = data
    rows = []
    recovery = []
    masks = []
    cases = [
        ("clean", 0, 0, 1),
        ("near_far", 0.05, 0, 1),
        ("far", 0.05, 10, 1),
        ("burst", 0.1, 10, 3),
        ("nearest", 0.1, 0, 3),
        ("onset", 0.10, 0, 3),
    ]
    for case, rate, minimum, burst in cases:
        mode = C["modes"][int(case == "nearest")]
        d, events, _ = inject(data, rate, mode, minimum, burst, case == "onset")
        bad = d.cone != v.data.cone
        pairs = references(d, C["gate"]["window"])
        dist = np.r_[0, np.linalg.norm(d.odom[:, :2], axis=1).cumsum()]
        if case == "onset":
            assert len(events) == 3
        settings = [("none", 3, 100, True)]
        for refs in C["refs"]:
            settings.extend([("hard", refs, 100, True), ("hard", refs, 100, False)])
            settings.extend(("soft", refs, a, True) for a in C["alphas"])
        if reset:
            settings = [("hard", r, 100, True) for r in C["refs"]]
        for kind, refs, alpha, protect in settings:
            opts = C["gate"] | dict(reset=reset, refs=refs, alpha=alpha, protect=protect)
            g, keep, score, flag = gate(d, kind, **opts, pairs=pairs)
            key = dict(
                scene=C["scenes"][i],
                seed=seed,
                case=case,
                gate=kind,
                refs=refs,
                alpha=alpha,
                protect=protect,
                reset=reset,
            )
            masks.append(
                dict(
                    **key,
                    swapped=np.packbits(bad).tobytes().hex(),
                    flagged=np.packbits(flag).tobytes().hex(),
                    unknown=np.packbits(np.isnan(score)).tobytes().hex(),
                )
            )
            longest = streak(d, flag)
            row = dict(
                **key,
                K=len(bad),
                KA=len(keep),
                bad=bad.sum(),
                hit=(bad & flag).sum(),
                false_positive=(~bad & flag).sum(),
                unknown=np.isnan(score).sum(),
                max_reject_streak=longest if kind == "hard" else 0,
                max_flag_streak=longest,
                clean_streak=streak(d, flag & ~bad),
            )
            for h in (0, C["huber"]):
                result = (
                    solve(g, (t[0], t[1][v.landmarks]), np.arange(len(keep)), h)
                    if g is not None
                    else dict(reason="coverage", huber=h)
                )
                rows.append(row | result)
            if case == "onset" and kind != "none":
                start = events[0][0]
                for cone in events[0][4:6]:
                    ids = np.flatnonzero(d.cone == cone)
                    if d.pose[ids[0]] != start:
                        continue
                    later = ids[d.pose[ids] >= start + 3]
                    passed = later[~flag[later] & np.isfinite(score[later])]
                    recovery.append(
                        dict(
                            **key,
                            cone=cone,
                            start=start,
                            unknown_pass=np.isnan(score[later]).sum(),
                            recovered=bool(len(passed)),
                            frames=d.pose[passed[0]] - start - 3 if len(passed) else np.nan,
                            metres=dist[d.pose[passed[0]]] - dist[start + 3]
                            if len(passed)
                            else np.nan,
                            streak=streak(d, flag & (d.cone == cone) & ~bad),
                        )
                    )
    return dict(raw=rows, recovery=recovery, masks=masks)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    data = execute(
        path,
        experiment,
        [(i, s, C["reset_after"] if "--reset" in sys.argv else 0) for i, s in jobs(C["dev"])],
    )["raw"]
    data.groupby(["case", "gate", "refs", "alpha", "protect", "huber"]).agg(
        n=("seed", "size"),
        success=("position", "count"),
        position=("position", "mean"),
        map=("map", "mean"),
        heading=("heading", "mean"),
        bad=("bad", "sum"),
        hit=("hit", "sum"),
        fp=("false_positive", "sum"),
        longest=("clean_streak", "max"),
    ).to_csv(path / "summary.csv")

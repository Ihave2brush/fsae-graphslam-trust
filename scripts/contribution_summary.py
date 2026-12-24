"""Within-cone contrasts, signed benefits and non-additivity by scene and seed."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from bridge import scene
from diagnose import cfg

from fsae_graphslam.core import wrap


def summarize(root):
    pairs = []
    features = []
    frames = []
    quality = []
    for path in sorted(root.glob("*-*/remove-*.csv.gz")):
        name, seed = path.parent.name.split("-")
        raw, _, _ = scene(cfg["scenes"].index(name), int(seed))
        s = np.r_[0, np.linalg.norm(raw.odom[:, :2], axis=1).cumsum()]
        yaw = np.r_[0, raw.odom[:, 2].cumsum()]
        df = pd.read_csv(path)
        key = dict(scene=name, seed=int(seed), case=df.case.iloc[0])
        ok = df.reason.isin(["step", "gradient"])
        quality.append(
            dict(
                **key,
                total=len(df),
                success=ok.sum(),
                coverage=(df.reason == "coverage").sum(),
                rebuilt=df.rebuilt_reason.notna().sum() if "rebuilt_reason" in df else 0,
                failed_rebuild=(~df.rebuilt_reason.dropna().isin(["step", "gradient"])).sum()
                if "rebuilt_reason" in df
                else 0,
            )
        )
        obs = df[df.level == "obs"].copy()
        obs["s"] = s[obs.frame]
        obs["bearing"] = obs.angle + yaw[obs.frame]
        g = obs.groupby("cone")
        obs["baseline"] = g.s.diff()
        obs["interval"] = g.frame.diff()
        obs["change"] = np.abs(wrap(g.bearing.diff()))
        obs["V"] = -1000 * obs.position
        obs["M"] = obs.V.abs()
        obs["curvature"] = np.r_[0, raw.odom[:, 2] / np.maximum(np.diff(s), 1e-10)][obs.frame]
        for label, mask, keep in [
            ("early", obs.seen <= 5, (obs.seen <= 5) | (obs.seen > 10)),
            ("far", obs.distance > 12, obs.seen > 0),
        ]:
            wide = obs[keep].groupby(["cone", mask[keep]]).M.median().unstack().dropna()
            if set(wide.columns) != {True, False}:
                continue
            diff = wide[True] - wide[False]
            pairs.append(
                dict(
                    **key, group=label, n=len(diff), wins=(diff > 0).sum(), median_mm=diff.median()
                )
            )
        for col in [
            "distance",
            "angle",
            "seen",
            "baseline",
            "interval",
            "change",
            "curvature",
            "consistency",
            "D",
            "risk",
        ]:
            tmp = obs[[col, "M", "V"]].dropna()
            rho = tmp.corr(method="spearman")
            features.append(
                dict(
                    **key,
                    feature=col,
                    n=len(tmp),
                    M=rho.loc[col, "M"],
                    V=rho.loc[col, "V"],
                    help=(tmp.V > 0).mean(),
                )
            )
        fr = df[(df.level == "frame") & ok].copy()
        by_frame = obs.groupby("frame")
        fr["sum_mm"] = fr.frame.map(by_frame.V.sum(min_count=1))
        fr.loc[fr.frame.map(by_frame.V.count()) != fr["size"], "sum_mm"] = np.nan
        fr["joint_mm"] = -1000 * fr.position
        frames.append(fr.assign(scene=name, seed=int(seed)))
    assert len(quality) == 45
    for name, rows in [("pairs", pairs), ("features", features), ("status", quality)]:
        pd.DataFrame(rows).to_csv(root / f"{name}.csv", index=False)
    pd.concat(frames).to_csv(root / "frames.csv.gz", index=False)
    print(pd.DataFrame(quality).sum(numeric_only=True))
    print(pd.DataFrame(pairs).groupby(["scene", "group"])[["n", "wins"]].sum())


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))

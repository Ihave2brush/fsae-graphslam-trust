"""Legacy replay and matched covariance / initialization contrasts."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from fsae_graphslam.core import huber_terms, initialize, linearize, optimize
from fsae_graphslam.elements import elements, layout, observe
from fsae_graphslam.large import LargeDesign, logdet
from fsae_graphslam.observations import generate
from fsae_graphslam.simulation import errors, modes, rms, simulate, variants


def scene(index, seed, mode=modes[1]):
    if index == 2:
        cfg = yaml.safe_load(Path("configs/sweep.yaml").read_text())
        return observe(layout(elements[0], 1, cfg), seed)
    d, t = simulate(variants[[0, 3][index]], mode, seed)
    return d, t, None


def metrics(d, t, y):
    pos, yaw, m = errors(d, y, t)
    return dict(position=rms(pos[1:]), heading=rms(yaw[1:]), map=rms(m))


def main(out):
    rows = []
    for i, stage, name, mode in [
        (0, 2, "T1-S0", "BEV"),
        (1, 3, "T1-L-R12", "constant"),
        (1, 3, "T1-L-R12", "BEV"),
        (2, 4, "E4-A-L", "BEV"),
    ]:
        key = modes[int(mode == "BEV")]
        d, t, _ = scene(i, 11, key)
        with gzip.open(f"results/runs/20261216-e{stage}/raw/{name}-{mode}-11.json.gz") as fh:
            original = json.load(fh)
        assert np.allclose(original["ranges"], np.linalg.norm(d.obs, axis=1))
        assert np.allclose(original["angles"], np.arctan2(d.obs[:, 1], d.obs[:, 0]))
        for cov, init in [("legacy_true", "first"), ("measured", "first"), ("measured", "median")]:
            v, _ = generate(d, key, covariance=cov)
            data = v.data
            x = initialize(data, init)
            design = LargeDesign(data, x)
            for old in original["results"]:
                b = old["b"]
                method = old["method"]
                if method not in ("Full", "Greedy", "Uniform", "Random"):
                    continue
                if method == "Full":
                    ids = list(range(b))
                elif method == "Greedy":
                    ids = list(design.greedy(b))
                elif method == "Uniform":
                    ids = list(design.uniform(b))
                else:
                    ids = list(
                        design.baseline(b, np.random.default_rng(original["selection_seed"]), False)
                    )
                y, info = optimize(data, x, ids=ids)
                score = logdet(design.matrix(ids))
                val = metrics(data, (t[0], t[1][v.landmarks]), y)
                if cov == "legacy_true":
                    assert ids == old["ids"] and np.allclose(
                        list(val.values()), old["rmse"], rtol=1e-8, atol=1e-10
                    )
                    assert (
                        abs(score - old["D"]) < 1e-5 and info["reason"] == old["solver"]["reason"]
                    )
                rows.append(
                    dict(
                        scene=name,
                        mode=mode,
                        method=method,
                        b=b,
                        cov=cov,
                        init=init,
                        D=score,
                        overlap=len(set(ids) & set(old["ids"])) / b,
                        reason=info["reason"],
                        **val,
                    )
                )
    pd.DataFrame(rows).to_csv(out / "bridge.csv", index=False)
    print("matched rows", len(rows) // 3)
    d, t, _ = scene(1, 101)
    import copy

    altered = copy.deepcopy(d)
    altered.obs[0, 0] += 3
    v, _ = generate(altered, modes[1])
    r = []
    for init in ("first", "median"):
        x = initialize(v.data, init)
        res, _ = linearize(v.data, x)
        _, weights = huber_terms(res, 3 * len(d.odom), 2)
        for h in (None, 2):
            y, info = optimize(v.data, x, huber=h)
            r.append(
                dict(
                    init=init,
                    huber=h,
                    first_weight=weights[0] if h else 1,
                    steps=info["iterations"],
                    reason=info["reason"],
                    **metrics(v.data, (t[0], t[1][v.landmarks]), y),
                )
            )
    pd.DataFrame(r).to_csv(out / "first.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

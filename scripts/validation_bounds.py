"""Check the frozen score on three representative E4.1 graphs."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from bridge import scene
from diagnose import cfg

from fsae_graphslam.core import initialize
from fsae_graphslam.observations import generate
from fsae_graphslam.reliable import Reliable, risk
from fsae_graphslam.simulation import modes


def check(args):
    i, rate = args
    raw, _, _ = scene(i, 211)
    d = generate(raw, modes[1])[0].data
    m = Reliable(d, initialize(d, "median"), risk(d)["risk"])
    b = m.k * rate // 100
    ids, record = m.certificate(b)
    greedy = m.score(m.greedy(b))
    rounded = m.score(ids)
    if record["upper"] is not None:
        assert max(greedy, rounded) <= record["upper"] + 1e-7
    return dict(
        scene=cfg["scenes"][i],
        seed=211,
        rate=rate,
        b=b,
        K=m.k,
        greedy=greedy,
        rounded=rounded,
        **record,
    )


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(6) as pool:
        df = pd.DataFrame(pool.map(check, [(i, r) for i in range(3) for r in (50, 95)]))
    df.to_csv(out / "bounds.csv", index=False)
    print(df.to_string(index=False))

"""Compare all E1 outputs, including ties and solver status, except timings."""

import json
import sys
from pathlib import Path

import numpy as np

root = Path("results/runs")
before = (root / "20261215-e1/raw.jsonl").read_text().splitlines()
after = (
    (Path(sys.argv[1]) if len(sys.argv) > 1 else root / "20261216-e0/e1-replay.jsonl")
    .read_text()
    .splitlines()
)
assert len(before) == len(after) == 12


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            if k not in ("seconds", "setup", "selection_s", "total_s"):
                compare(a[k], b[k])
    elif isinstance(a, list):
        for x, y in zip(a, b, strict=True):
            compare(x, y)
    elif isinstance(a, float):
        assert np.isclose(a, b, rtol=1e-9, atol=1e-10), (a, b)
    else:
        assert a == b, (a, b)


for old, new in zip(before, after, strict=True):
    run = json.loads(new)
    assert len(run["subsets"]) == 49 and len(run["comparisons"]) == 5 and run["failed"] == 0
    compare(json.loads(old), run)
print("12 cases, 588 subgraphs, 60 budgets: all non-timing fields match (rtol=1e-9, atol=1e-10)")

"""Independent follow-up for SQP runs exhausting the original iteration budget."""

import gzip
import json
import sys
from pathlib import Path

from sweep import evaluate

from fsae_graphslam.core import initialize, optimize
from fsae_graphslam.large import LargeDesign
from fsae_graphslam.simulation import modes, simulate, variants

folder = Path(sys.argv[1])
for path in sorted((folder / "raw").glob("*.gz")):
    with gzip.open(path, "rt") as stream:
        data = json.load(stream)
    for row in data["results"]:
        if row["relaxation"].get("gap", 0) <= 0.02:
            continue
        variant = next(v for v in variants if v["id"] == data["scene"])
        d, truth = simulate(variant, modes[int(data["mode"] == "BEV")], data["seed"])
        x = initialize(d)
        a = LargeDesign(d, x)
        ids, report = a.bound(row["b"], limit=500)
        assert report["gap"] <= 0.02 and report["violation"] < 1e-6
        y, info = optimize(d, x, ids=ids)
        assert info["reason"] in ("step", "gradient")
        new = evaluate(d, truth, y, a, list(ids), "SQP")
        assert new["D"] <= report["upper"] + 1e-6
        print(
            json.dumps(
                dict(
                    file=path.name,
                    changed=list(ids) != row["ids"],
                    ids=ids,
                    refined=report,
                    solver=info,
                    metrics=new,
                ),
                allow_nan=False,
            )
        )

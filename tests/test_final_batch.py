import sys
from pathlib import Path

sys.path.insert(0, str(Path("scripts").resolve()))
from trust_final import CFG, batch, run  # noqa: E402


def test_frozen_gn_batches():
    sweep, jobs = batch("sweep")
    assert len(set(sweep)) == 72
    assert len({(m, run.encode(p)) for _, m, _, p in jobs}) == 19
    assert {"M5-r0-15", "M5-gamma-1.5", "M5-CAL", "M5"} <= {j[0] for j in jobs}
    graphs, models = batch("holdout")
    assert len(set(graphs)) == 120 and len(models) == 5
    assert all(method == "GN" for _, _, method, _ in jobs + models)
    assert (
        len(
            set(CFG["seeds"] + CFG["trackdrive"] + run.PLAN["development"] + run.PLAN["validation"])
        )
        == 16
    )

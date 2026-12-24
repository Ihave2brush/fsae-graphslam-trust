import sys
from pathlib import Path

sys.path.insert(0, str(Path("scripts").resolve()))
from drive_replay import stop  # noqa: E402


def test_gn_cap_order_and_tolerance():
    h = [dict(gradient=1.0, step_inf=1e-7), dict(gradient=1.0, step_inf=1e-10)]
    assert stop(h, 1, 1e-6) == (0, "step")
    assert stop(h, 1, 1e-9) == (1, "iteration_cap")
    assert stop(h, 2, 1e-9) == (1, "step")
    h[1]["gradient"] = 1e-10
    assert stop(h, 1, 1e-9) == (1, "gradient")

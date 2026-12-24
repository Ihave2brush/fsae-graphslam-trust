from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml
from scipy.linalg import cho_factor, cho_solve

import fsae_graphslam


def test_numerical_environment():
    config = Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml"
    case = yaml.safe_load(config.read_text(encoding="utf-8"))
    matrix = np.asarray(case["matrix"], dtype=float)
    rhs = np.asarray(case["rhs"], dtype=float)
    solution = cho_solve(cho_factor(matrix), rhs)
    np.testing.assert_allclose(pd.Series(solution).to_numpy(), case["expected"])
    assert matplotlib.__version__
    assert fsae_graphslam.__doc__

"""Pure scheduling metadata. No measurement generation or solver calls."""

from itertools import product
from pathlib import Path

import yaml

from .trust import MODELS

CONFIG = Path("configs/p1_trust.yaml")


def validate(c):
    groups = c["groups"]
    scenes = [s for group in groups.values() for s in group]
    dev, val = c["development"], c["validation"]
    if (
        len(dev) != 3
        or len(val) != 5
        or len(set(dev + val)) != 8
        or any(type(s) is not int or s < 0 for s in dev + val)
    ):
        raise ValueError("invalid or overlapping seeds")
    if (
        len(scenes) != 25
        or len(set(scenes)) != 25
        or len(groups["V1"]) != 3
        or set(c["scenarios"])
        != {"clean", "isolated", "burst", "nearest", "far_outlier", "dropout", "drift", "mixed"}
        or tuple(c["models"]) != MODELS
        or c["methods"] != ["GN", "LM"]
    ):
        raise ValueError("invalid comparison matrix")
    for axes in c["sensitivity"].values():
        for key, values in axes.items():
            if c["fixed"][key] not in values or len(set(values)) != len(values):
                raise ValueError("invalid candidate grid")
    return c


PLAN = validate(yaml.safe_load(CONFIG.read_text()))


def graphs(group):
    if group == "D":
        return product(PLAN["groups"]["V1"], PLAN["scenarios"], PLAN["development"])
    return product(PLAN["groups"][group], PLAN["scenarios"], PLAN["validation"])


def candidates(group="D"):
    if group != "D":
        raise ValueError("sensitivity requires development data")
    base = PLAN["fixed"]
    for model, axes in PLAN["sensitivity"].items():
        yield model, "fixed", base.copy()
        for key, values in axes.items():
            for v in values:
                if v != base[key]:
                    yield model, f"{key}-{v}", base | {key: v}

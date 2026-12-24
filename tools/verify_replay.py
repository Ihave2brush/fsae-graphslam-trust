"""Check each replay against all archived prefixes and association labels."""

import json
from math import isclose
from pathlib import Path


def load(case="burst"):
    return json.loads(
        Path(f"docs/data/{case}.js").read_text().removeprefix("const replay=").removesuffix(";\n")
    )


def verify(data):
    case = next(
        k
        for k, g in json.loads(Path("configs/replay_cases.json").read_text()).items()
        if data["graph"] == g
    )
    archive = json.loads(Path(f"results/manifests/{case}.json").read_text())
    frames = data["frames"]
    if (
        len(frames) != (151 if case == "burst" else len(archive["M1"]["rows"]))
        or frames[0]["rows"]
        or data["models"] != list(archive)
    ):
        raise ValueError("Wrong frame count, initial state or model order")
    swaps = {"burst": 186, "isolated": 88, "circuit": 464}
    if sum(a != b for f in frames for a, b, _ in f["obs"]) != swaps.get(case, 0):
        raise ValueError("Incorrect swap count")
    final = len(data["truth"]) - 1
    expected = sorted(set(range(0, final + 1, 1 if case == "burst" else 5)) | {final})
    if [f["frame"] for f in frames] != expected or len(data["side"]) != len(data["cones"]):
        raise ValueError("Invalid sampling or cone labels")
    by_frame = {r["frame"]: r for r in frames}
    for i, ref in enumerate(archive.values()):
        if data["hash"] != ref["hash"] or data["graph"] != ref["graph"]:
            raise ValueError("Measurement fingerprint mismatch")
        for old in ref["rows"]:
            f = old["frame"]
            row = by_frame[f]["rows"][i] if f else {"reason": "timeline"}
            for key in ("reason", "initial", "iterations", "map", "position"):
                a, b = row.get(key), old[key]
                if a != b and not (
                    key in ("map", "position")
                    and a is not None
                    and b is not None
                    and isclose(a, b, abs_tol=1e-8, rel_tol=0)
                ):
                    raise ValueError((f, i, key, a, b))
    for f, frame in enumerate(frames[1:], 1):
        if len(frame["rows"]) != 3:
            raise ValueError("Missing model")
        if len({r["initial"] for r in frame["rows"]}) != 1:
            raise ValueError("Models used different initializations")
        for row in frame["rows"]:
            if ("poses" in row) != (row["reason"] in ("step", "gradient")):
                raise ValueError("Invalid convergence status")
            if "poses" in row and (
                len(row["poses"]) != f + 1
                or len(row["cones"]) != len(frame["ids"])
                or len(row["residuals"]) != len(frame["obs"])
                or len(row["weights"]) != len(frame["obs"])
                or not all(0 <= w <= 1 for w in row["weights"])
            ):
                raise ValueError(f"Inconsistent state at frame {f}")


if __name__ == "__main__":
    for name in json.loads(Path("configs/replay_cases.json").read_text()):
        data = load(name)
        verify(data)
        print(name, len(data["frames"]), "verified time points")

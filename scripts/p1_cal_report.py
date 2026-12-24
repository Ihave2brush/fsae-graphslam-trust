"""Audit raw CAL and fixed runs on identical prefixes, without re-solving."""

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
from p1_cal_full import FORMAL, JOBS, ROOT, gm, huber, matrix, read, run


@lru_cache(None)
def cached(p):
    return read(p)


def audit(item):
    stage, g = item
    k = run.key(g)
    historical = next(name for name, tracks in run.PLAN["groups"].items() if g[0] in tracks)
    folder = FORMAL / historical
    idx = (folder / k / "index.json").read_bytes()
    assert run.digest(idx) == cached(folder / "complete.json")[k]
    index = json.loads(idx)
    assert index["graph"] == list(g)
    hashes = {}
    records = []
    stamp = None
    for model, method, source in [
        (m, a, None) for m in run.PLAN["models"] for a in run.PLAN["methods"]
    ] + [(m + "-CAL", a, tag) for tag, m, a, _ in JOBS]:
        if source is None:
            ref = f"{historical}/{k}/{model}-{method}-fixed.json.gz"
            path = FORMAL / ref
            expected = index["files"][ref]
        else:
            screen = huber if model == "M2b-CAL" else gm
            base = screen.ROOT / "data/graphs" if stage == "screen" else ROOT / stage
            path = base / k / (source + ".json.gz")
            expected = (
                cached(screen.ROOT / "tables/hashes.json")[f"graphs/{k}/{path.name}"]
                if stage == "screen"
                else None
            )
            bench = (base / k / "benchmark.json").read_bytes()
            assert run.digest(bench) == cached(base / "benchmarks.json")[k]
            b = json.loads(bench)
            assert b["hash"] == index["hash"] and b["graph"] == list(g)
            assert [source, model[:-4], method, gm.P] in b["jobs"]
        raw = path.read_bytes()
        digest = run.digest(raw)
        if expected is not None:
            assert digest == expected, path
        else:
            hashes[str(path.relative_to(ROOT / stage))] = digest
        obj = json.loads(gzip.decompress(raw))
        assert obj["graph"] == list(g) and obj["hash"] == index["hash"]
        v = obj["value"]
        f = v["full"]
        times = v["timing"]
        valid = all(t["reason"] == f["reason"] for t in times["trials"])
        assert len(times["trials"]) == 3
        if source:
            assert times == b["timings"][source]
            assert (f"{k}/{path.name}" in cached(base / "order_replays.json")) == (not valid)
        frames = v["frames"] + [f]
        initial = [(r["frame"], r.get("initial")) for r in frames]
        if stamp is None:
            stamp = initial
        assert stamp == initial and sum(h is not None for _, h in initial) == v["attempted"], path
        records.append(
            dict(
                stage=historical,
                track=g[0],
                scene=g[1],
                seed=g[2],
                method=method,
                model=model,
                reason=f.get("detail") or f["reason"],
                map_cm=100 * f["map"] if "map" in f else None,
                pos_cm=100 * f["position"] if "position" in f else None,
                heading_deg=np.degrees(f["heading"]) if "heading" in f else None,
                iters=f["iterations"],
                ms=times["median_ms"] if valid else None,
                attempted=v["attempted"],
                failed=v["numerical_failed"],
                confirmed_m=v["confirmed_m"],
                before_cm=100 * v["before"]["map"] if "map" in v.get("before", {}) else None,
            )
        )
        del obj, v, frames, f
    return hashes, records


def write(path, text):
    if path.exists():
        assert path.read_text() == text, path
    else:
        path.write_text(text)


def summarize(stage, gs):
    folder = ROOT / stage
    folder.mkdir(exist_ok=True)
    if stage != "screen":
        assert read(folder / "manifest.json")["graphs"] == [list(g) for g in gs]
    hashes = {}
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for h, r in pool.map(audit, [(stage, g) for g in gs]):
            hashes.update(h)
            rows.extend(r)
    assert len(hashes) == (0 if stage == "screen" else len(gs) * 4)
    df = pd.DataFrame(rows)
    assert len(df) == len(gs) * 18
    write(folder / "endpoints.csv", df.to_csv(index=False))
    lines = [
        f"# {ROOT.name} ／ {stage}",
        "",
        f"{len(gs)} 張圖，九模型逐時初值與量測一致。"
        "各列採自身成功終點，配對結果另列。耗時排除停止原因不一致者。",
        "",
        "|模型|方法|終點成功|平均地圖 cm|平均位置 cm|時間中位數 ms|逐時失敗／嘗試|",
        "|---|---|---|---|---|---|---|",
    ]
    for (model, method), a in df.groupby(["model", "method"]):
        ok = a.dropna(subset=["map_cm"])
        lines.append(
            f"|{model}|{method}|{len(ok)}/{len(a)}|{ok.map_cm.mean():.3f}|"
            f"{ok.pos_cm.mean():.3f}|{ok.ms.median():.2f}|{a.failed.sum()}/{a.attempted.sum()}|"
        )
    write(folder / "report.md", "\n".join(lines) + "\n")
    hashes["endpoints.csv"] = run.digest((folder / "endpoints.csv").read_bytes())
    run.check_or_save(folder / "complete.json", hashes)
    cal = df[df.model.str.endswith("-CAL")]
    return (
        f"{len(gs)} 張圖，CAL 終點收斂 {cal.map_cm.count()}/{len(cal)}，"
        f"逐時未收斂 {cal.failed.sum()}/{cal.attempted.sum()}"
    )


if __name__ == "__main__":
    import sys

    assert __debug__
    stage = sys.argv[1]
    print(summarize(stage, gm.GRAPHS if stage == "screen" else matrix()[stage]))

"""Host coordinator for the approved CAL stages and their local commits."""

import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd
from p1_cal_full import ROOT, gm, matrix, read, run
from p1_cal_report import summarize, write
from p1_trust_batch import git, guard

KEYS = ["track", "scene", "seed"]
CORE = ["M2", "M2b", "M2b-CAL", "M5", "M5-CAL"]


def integrate(stages):
    parts = []
    for stage in stages:
        folder = ROOT / stage
        path = folder / "endpoints.csv"
        assert run.digest(path.read_bytes()) == read(folder / "complete.json")["endpoints.csv"]
        parts.append(pd.read_csv(path))
    df = pd.concat(parts, ignore_index=True)
    assert len(df) == 18000 and not df.duplicated(KEYS + ["method", "model"]).any()
    assert df.groupby(KEYS).size().eq(18).all()
    dest = ROOT / "combined"
    dest.mkdir(exist_ok=True)
    write(dest / "endpoints.csv", df.to_csv(index=False))
    metrics = []
    for method, d in df.groupby("method"):
        for scope, group in [
            ("all", d),
            ("additional", d[~d.track.isin(gm.CFG["tracks"])]),
            *d.groupby("scene"),
            *d.groupby("stage"),
        ]:
            for cohort, models in [
                ("nine", run.PLAN["models"] + ["M2b-CAL", "M5-CAL"]),
                ("five", CORE),
                ("Huber", ["M2b", "M2b-CAL"]),
                ("GM", ["M5", "M5-CAL"]),
                ("CAL", ["M2b-CAL", "M5-CAL"]),
                ("M2-H", ["M2", "M2b-CAL"]),
                ("M2-G", ["M2", "M5-CAL"]),
            ]:
                g = group[group.model.isin(models)]
                ok = g.groupby(KEYS).map_cm.transform("count") == len(models)
                timed = ok & (g.groupby(KEYS).ms.transform("count") == len(models))
                for model, a in g.groupby("model"):
                    b = a.loc[ok.loc[a.index]]
                    t = a.loc[timed.loc[a.index]]
                    metrics.append(
                        dict(
                            method=method,
                            scope=scope,
                            cohort=cohort,
                            model=model,
                            total=len(a),
                            success=a.map_cm.count(),
                            common=len(b),
                            timed=len(t),
                            map_mean=b.map_cm.mean(),
                            map_median=b.map_cm.median(),
                            map_p95=b.map_cm.quantile(0.95),
                            pos_mean=b.pos_cm.mean(),
                            heading_mean=b.heading_deg.mean(),
                            ms=t.ms.median(),
                            iterations=b.iters.mean(),
                            failed=a.failed.sum(),
                            attempted=a.attempted.sum(),
                        )
                    )
    table = pd.DataFrame(metrics)
    write(dest / "metrics.csv", table.to_csv(index=False))
    lines = [
        "# CAL 全矩陣｜九模型，1,000 張圖",
        "",
        "七個固定版與兩個 CAL 各有 GN、LM。終點成功率以全部圖為分母，"
        "精度與迭代數只計同一求解器共同成功的圖，"
        "時間另排除計時與評估停止原因不符者。"
        "平均 RMSE 以圖等權。各求解器的分母不同。",
        "",
    ]
    for cohort in ["nine", "five", "Huber", "GM", "CAL", "M2-H", "M2-G"]:
        lines.extend(
            [
                f"## {cohort}",
                "",
                "|求解器|方法|成功|共同|地圖平均 cm|地圖中位 cm|地圖 P95 cm|"
                "位置平均 cm|航向平均 °|平均迭代|計時數|時間中位 ms|",
                "|---|---|---|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for r in table[(table.scope == "all") & (table.cohort == cohort)].itertuples():
            lines.append(
                f"|{r.method}|{r.model}|{r.success}/{r.total}|{r.common}|{r.map_mean:.3f}|"
                f"{r.map_median:.3f}|{r.map_p95:.3f}|{r.pos_mean:.3f}|{r.heading_mean:.3f}|"
                f"{r.iterations:.2f}|{r.timed}|{r.ms:.2f}|"
            )
        lines.append("")
    lines.append(
        "[逐圖結果](endpoints.csv) · [分情境、分階段、另 800 圖與共同樣本統計](metrics.csv)"
    )
    write(dest / "report.md", "\n".join(lines) + "\n")
    return "1,000 張圖、18,000 列，分列九模型、五模型與成對共同成功樣本"


def batch():
    rev = git("rev-parse", "HEAD")
    stages = {"screen": gm.GRAPHS, **matrix()}
    for stage in [*stages, "combined"]:
        guard(rev)
        folder = ROOT / stage
        report = folder / "report.md"
        if git("ls-files", "--", str(report)):
            continue
        if stage == "combined":
            summary = integrate(stages)
        else:
            if stage != "screen" and not (folder / "order_replays.json").exists():
                subprocess.run(
                    ["scripts/docker_run.sh", "python", "scripts/p1_cal_full.py", stage], check=True
                )
            guard(rev)
            summary = summarize(stage, stages[stage])
        guard(rev)
        stamp = datetime.now().astimezone().isoformat(timespec="seconds")
        msg = f"{stamp}，{summary}。[階段報告]({report})。"
        for name in ["PROGRESS.md", "RESULTS.md"]:
            with Path(name).open("a") as f:
                print(
                    f"\n### {ROOT.name}／{stage}｜P4-SWEEP、P4-TRACK、P5-REPORT\n\n{msg}"
                    f"批次 {rev[:8]}，設定、種子與命令見[執行說明]({ROOT}/README.md)。",
                    file=f,
                )
        paths = [str(folder), "PROGRESS.md", "RESULTS.md"]
        git("add", "--", *paths)
        git("diff", "--cached", "--check")
        git("commit", "--quiet", "-m", f"CAL {stage}：{summary}", "--only", "--", *paths)
        print(stage, git("rev-parse", "--short", "HEAD"), summary, flush=True)


if __name__ == "__main__":
    raise SystemExit("Archive-only coordinator. See README.md")

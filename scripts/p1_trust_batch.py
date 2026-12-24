"""Run and commit the approved P1 Trust stages serially on the host."""

import hashlib
import json
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median

ROOT = Path("results/runs/20261217-trust-formal")
STAGES = dict(D1=72, D2=72, D3=72, V1=120, V2=320, V3=280, V4=160, V5=40, V6a=40, V6b=40)


def git(*args):
    if args[0] not in {"branch", "config", "diff", "ls-files", "merge-base", "rev-parse", "status"}:
        raise RuntimeError("Repository writes are disabled in the replay distribution")
    return subprocess.check_output(["git", *args], text=True).strip()


def guard(revision):
    if git("branch", "--show-current") != "p1-trust" or git("diff", "--cached", "--name-only"):
        raise RuntimeError("unexpected branch or staged edits")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("tracked edits pending")
    if git("diff", "--name-only", revision, "--", "scripts", "src", "configs", "uv.lock"):
        raise RuntimeError("research sources changed")
    if git("config", "--list", "--name-only").splitlines().count("core.hookspath") or any(
        not p.name.endswith(".sample")
        for p in Path(git("rev-parse", "--git-path", "hooks")).glob("*")
    ):
        raise RuntimeError("review hooks before continuing")


def report(folder, count):
    seal = json.loads((folder / "complete.json").read_text())
    if len(seal) != count:
        raise ValueError("wrong graph count")
    reasons = Counter()
    short = Counter()
    rows = []
    for name, expected in seal.items():
        data = (folder / name / "index.json").read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(name)
        index = json.loads(data)
        for file, digest in index["files"].items():
            path = folder.parent / file
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(file)
            if path.name == "short.json.gz":
                import gzip

                for item in json.loads(gzip.decompress(path.read_bytes()))["value"]:
                    short[item.get("method"), item["reason"]] += 1
        rows.extend(index["rows"])
    for r in rows:
        s = r["stats"]
        reasons[s.get("detail") or s["reason"]] += 1
    failed = sum("position" not in r["stats"] for r in rows)
    summary = f"{count} 張圖，{len(rows)} 列全段結果，未出解 {failed} 列"
    lines = [
        f"# P1 Trust {folder.name}",
        "",
        summary + "。固定與選定版可能共用結果，各列按設定計數。",
        "全段停止原因 " + str(dict(reasons)),
        "",
        "下表為各組有解列的描述性中位數，缺值略過。"
        "各組收斂分母可能不同，正式比較另見 paired.json 的共同收斂配對。",
        "",
        "|設定|模型|方法|有解／總數|位置 cm|地圖 cm|確認 m|全段 ms|",
        "|---|---|---|---|---|---|---|---|",
    ]
    if short:
        lines[3:3] = ["短圖停止原因 " + str(dict(short)), ""]
    groups = {}
    for r in rows:
        groups.setdefault((r["label"], r["model"], r["method"]), []).append(r["stats"])
    for key, stats in sorted(groups.items()):
        good = [s for s in stats if "position" in s]
        cells = [*key, f"{len(good)}/{len(stats)}"]
        for field, scale in (("position", 100), ("map", 100), ("confirmed_m", 1), ("median_ms", 1)):
            values = [s[field] * scale for s in good if s[field] is not None]
            cells.append(f"{median(values):.3f}" if values else "—")
        lines.append("|" + "|".join(cells) + "|")
    if folder.name == "D3":
        selection = json.loads((folder.parent / "selection.json").read_text())
        lines.extend(
            [
                "",
                "凍結參數 " + str(selection["chosen"]),
                "入選結果（None 表示沿用固定版） " + str(selection["decisions"]),
            ]
        )
    return summary, "\n".join(lines) + "\n"


def scale(rev, scheduler):
    path = ROOT / "scaling.json"
    if git("ls-files", "--", str(path)):
        if git("diff", "--name-only", scheduler, "--", "scripts"):
            raise RuntimeError("scheduler changed")
        return
    if not path.exists():
        subprocess.run(
            [
                "scripts/docker_run.sh",
                "env",
                "FSAE_REVISION=" + rev,
                "python",
                "scripts/p1_trust_parallel.py",
                str(ROOT),
                "probe",
            ],
            check=True,
        )
    info = json.loads(path.read_bytes())
    if len(info["hashes"]) != 96 or info["workers"] not in (8, 12):
        raise ValueError("invalid scaling result")
    guard(scheduler)
    paths = [str(path), "PROGRESS.md", "RESULTS.md"]
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    for name in paths[1:]:
        with Path(name).open("a") as out:
            print(
                f"\n### {ROOT.name}／平行校驗（P4-TRACK）\n\n{stamp}，排程 {scheduler}。"
                f"非正式種子 501–524，M5 LM 共 96 組，逐次紀錄雜湊一致。"
                f"各程序數耗時（秒）{info['seconds']}，採用 {info['workers']} 個程序。"
                f"[原始結果]({path})。重現見[手冊](docs/p1_trust_parallel.md)。",
                file=out,
            )
    git("add", "--", *paths)
    git("diff", "--cached", "--check")
    git(
        "commit",
        "--quiet",
        "-m",
        "P1 Trust：封存 V4 後平行校驗與程序數選擇",
        "--only",
        "--",
        *paths,
    )
    print("scaling", git("rev-parse", "--short", "HEAD"), flush=True)


def run(scheduler=None):
    manifest = ROOT / "manifest.json"
    rev = (
        json.loads(manifest.read_text())["commit"]
        if manifest.exists()
        else git("rev-parse", "HEAD")
    )
    if scheduler:
        guard(scheduler)
        changes = set(
            git(
                "diff", "--name-only", rev, "--", "scripts", "src", "configs", "uv.lock"
            ).splitlines()
        )
        if changes != {
            "scripts/p1_trust_batch.py",
            "scripts/p1_trust_parallel.py",
            "scripts/p1_trust_handoff.py",
        }:
            raise RuntimeError("unexpected changes to frozen sources")
        if not git("ls-files", "--", str(ROOT / "V3/report.md")):
            raise RuntimeError("missing V3 commit")
    for stage, count in STAGES.items():
        folder = ROOT / stage
        page = folder / "report.md"
        if git("ls-files", "--", str(page)):
            continue
        guard(scheduler or rev)
        print(datetime.now().isoformat(), stage, rev, scheduler, flush=True)
        if scheduler and stage == "V4":
            if not (folder / "complete.json").is_file():
                raise RuntimeError("V4 must finish serially before handoff")
            # Recheck every artifact before replaying the original index-only finalization.
            report(folder, count)
        parallel = scheduler and stage in ("V5", "V6a", "V6b")
        if parallel:
            scale(rev, scheduler)
            args = ["scripts/p1_trust_parallel.py", str(ROOT), stage]
        else:
            if scheduler and stage != "V4":
                raise RuntimeError("missing earlier stage")
            args = ["scripts/p1_trust_run.py", stage, "--execute", str(ROOT)]
        subprocess.run(
            ["scripts/docker_run.sh", "env", "FSAE_REVISION=" + rev, "python", *args], check=True
        )
        summary, body = report(folder, count)
        guard(scheduler or rev)
        if parallel:
            plan = json.loads((folder / "parallel.json").read_bytes())
            summary += (
                f"，{plan['workers']} 個程序，正式計時固定 CPU "
                f"{plan['timing_cpu']}，排程 {scheduler}"
            )
            body += f"\n{summary}。詳見 [平行規格](../../../../docs/p1_trust_parallel.md)。\n"
        page.write_text(body)
        stamp = datetime.now().astimezone().isoformat(timespec="seconds")
        title = f"### {ROOT.name}／{stage}（P2-FULL、P4-SWEEP、P4-TRACK）"
        link = f"[{stage} 報告]({page})"
        with Path("PROGRESS.md").open("a") as out:
            print(f"\n{title}\n\n{stamp} 已完成索引與檔案雜湊核對。{link}。", file=out)
        with Path("RESULTS.md").open("a") as out:
            print(
                f"\n{title}\n\n{stamp}，{summary}。{link}。來源 {rev}，"
                "Docker bench，configs/p1_trust.yaml，種子與重現命令見"
                "[執行手冊](docs/p1_trust_run.md#正式批次)。",
                file=out,
            )
        paths = [str(folder), "PROGRESS.md", "RESULTS.md"]
        if stage == "D1":
            paths.append(str(manifest))
        if stage == "D3":
            paths.extend(str(ROOT / name) for name in ("selection.json", "frozen.json"))
        git("add", "--", *paths)
        git("diff", "--cached", "--check")
        print(
            git(
                "commit",
                "--quiet",
                "-m",
                f"P1 Trust {stage}：封存模擬、失敗與階段報告",
                "--only",
                "--",
                *paths,
            ),
            git("rev-parse", "--short", "HEAD"),
            flush=True,
        )


if __name__ == "__main__":
    raise SystemExit("Archive-only coordinator. See README.md")

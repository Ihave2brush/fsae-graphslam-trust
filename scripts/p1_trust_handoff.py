"""Install the tested scheduler only after the original serial V4 has started."""

import fcntl
import os
import sys
import time
from pathlib import Path

from p1_trust_batch import ROOT, git, guard


def handoff(revision):
    base = git("rev-parse", "8e49464^{commit}")
    if git("rev-parse", "p1-trust-parallel") != revision:
        raise RuntimeError("unexpected scheduler revision")
    guard(base)
    with Path(".git/p1-trust.lock").open("a") as lock:
        while not any((ROOT / "V4").glob("*/audit.json.gz")):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(10)
            else:
                raise RuntimeError("serial supervisor exited before V4")
        guard(base)
        if not git("ls-files", "--", str(ROOT / "V3/report.md")) or (ROOT / "V5").exists():
            raise RuntimeError("expected committed V3 and serial V4")
        if git("merge-base", "HEAD", revision) != base:
            raise RuntimeError("unexpected base")
        print("V4 active, installing scheduler", revision, flush=True)
        git("merge", "--no-ff", "-m", "P1 Trust：整合 V5 平行排程，保留 V4 單核執行", revision)
        # The running supervisor checks the source revision after its Docker child exits.
        # It releases this lock before the new supervisor validates and commits V4.
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (ROOT / "V4/complete.json").is_file() or (ROOT / "V5").exists():
            raise RuntimeError("incomplete V4 or conflicting V5")
        print("serial V4 finished, checking seals", flush=True)
        os.execv(
            sys.executable,
            [
                sys.executable,
                "-u",
                "scripts/p1_trust_batch.py",
                "--execute-and-commit",
                "--scheduler-revision",
                revision,
            ],
        )


if __name__ == "__main__":
    raise SystemExit("Archive-only coordinator. See README.md")

"""Frozen E4.1 suite."""

import sys
from pathlib import Path

import yaml
from paired import sweep
from phases import run
from timeline import timeline

if __name__ == "__main__":
    config = yaml.safe_load(Path("configs/validation.yaml").read_text())
    jobs = [
        (i, s, c, p) for i in range(3) for s in config["seeds"] for c, p in config["cases"].items()
    ]
    mode = sys.argv[1]
    fn, extra = {"batch": (sweep, True), "prefix": (timeline, config["rates"])}[mode]
    run(Path(sys.argv[2]), [(*job, extra) for job in jobs], fn)

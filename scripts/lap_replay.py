"""Render archived E5 batch estimates without re-solving or interpolating poses."""

import subprocess
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

src = Path("results/runs/20261216-phase5-track")
out = Path(sys.argv[1])
out.mkdir(exist_ok=False)
g = np.load(src / "geometry.npz")
s, t, p = g["station"], g["time"], g["poses"][:, :2]
raw = pd.read_csv(src / "raw.csv").query("part=='lap'")
methods = ["Full", "Uniform", "joint"]
colors = ["#007b74", "#4265c8", "#c45624"]
names = ["Full 全留", "Uniform 均勻取半", "joint 聯合選取一半"]
ink = "#142f46"
mpl.rcParams.update(
    {
        "font.family": "Noto Sans CJK JP",
        "font.size": 12,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bdd0dd",
        "figure.facecolor": "#fafcfe",
        "axes.facecolor": "#fafcfe",
    }
)
runs = {}
for seed in (401, 409, 419):
    d = dict(np.load(src / f"{seed}-lap.npz"))
    np.testing.assert_allclose(p, d["poses"][:, :2])
    for m in methods + ["Odometry"]:
        e = np.linalg.norm(d[m][:, :2] - p, axis=1)
        r = raw[(raw.seed == seed) & (raw.method == m)].iloc[0]
        np.testing.assert_allclose([np.mean(e[1:] ** 2) ** 0.5, e[-1]], [r.position, r.end_error])
        if m != "Odometry":
            np.testing.assert_allclose(
                np.mean(np.sum((d[m + "_map"] - d["cones"]) ** 2, axis=1)) ** 0.5, r["map"]
            )
        d[m + "_err"] = e * 100
    runs[seed] = d

fig = plt.figure(figsize=(12.8, 8), dpi=100)
fig.text(0.055, 0.93, "240 m  全圈定位重播", size=23, weight="bold")
fig.text(
    0.056,
    0.875,
    "E5    /    正常 BEV 雜訊    •    138 顆角錐    •    含 6 m 起跑段    •    全圈離線估測",
    size=13,
)
ax = fig.add_axes([0.05, 0.385, 0.9, 0.45])
ax.set_aspect("equal")
ax.set_axis_off()
ax.plot(*p.T, lw=25, c="#e0eaf1", solid_capstyle="round")
ax.plot(*p.T, lw=1.8, c=ink, ls="--", label="真實路徑")
d = runs[409]
ax.scatter(*d["cones"].T, s=17, color="#73889c", marker="^", label="真實錐位")
ax.scatter(
    *d["Full_map"].T, s=24, edgecolors=colors[0], facecolors="none", lw=0.9, label="Full 估計錐位"
)
ax.plot(*d["Odometry"][:, :2].T, lw=1.7, color="#ac5791", ls=":", label="純里程計")
ax.plot(*d["Full"][:, :2].T, lw=1.8, c=colors[0], label="Full 軌跡")
ax.set(xlim=(-19, 96), ylim=(-5, 32))
ax.legend(
    loc="center", bbox_to_anchor=(0.50, 0.49), ncol=3, frameon=False, fontsize=11, columnspacing=1.4
)
ax.text(6, 4, "起終點 →", ha="center", fontsize=11)
ax.text(42, 21, "←  行進方向", ha="center", fontsize=11)
ax.scatter([6, 6], [-1.8925, 1.8925], marker="^", s=44, c="#ef8b18", zorder=5)
chart = fig.add_axes([0.075, 0.107, 0.87, 0.215])
chart.set(
    xlim=(-6, 240), xticks=np.arange(0, 241, 20), xlabel="沿賽道距離（m）", ylabel="位置誤差（cm）"
)
chart.grid(axis="y", color="#dae4eb")
chart.set_ylim(0, 28)
chart.axvspan(220.21, 240, color="#e2e9ef")
chart.text(230, 25, "重訪區", ha="center", fontsize=10)


def lines(errors):
    for e, c, n in zip(errors, colors, names, strict=True):
        chart.plot(s, e, color=c, lw=2, label=n)
    chart.legend(loc="upper left", bbox_to_anchor=(0, 1.28), ncol=3, frameon=False)


fig.text(0.94, 0.935, "地圖  /  種子 409", ha="right", size=15)
lines([np.mean([v[m + "_err"] for v in runs.values()], axis=0) for m in methods])
fig.text(0.94, 0.35, "下圖為三組種子各位置的平均誤差", ha="right", fontsize=11)
fig.savefig(out / "lap.png", dpi=145)
fig.texts[-1].remove()
fig.texts[-1].remove()
for line in list(chart.lines):
    line.remove()
lines([d[m + "_err"] for m in methods])
fig.text(0.94, 0.938, "種子 409    /    30 fps", ha="right", size=14)
fig.text(0.94, 0.35, "全圈解回放，非即時估測", ha="right", fontsize=11)
(marker,) = ax.plot([], [], "o", ms=11, mec="white", mew=2, color=colors[0], zorder=8)
(od,) = ax.plot([], [], "o", ms=8, mec="white", color="#ac5791", zorder=7)
cursor = chart.axvline(-6, color=ink, lw=1)
label = fig.text(0.94, 0.875, "", ha="right", size=13, color=colors[0])
canvas = fig.canvas
canvas.draw()
bg = canvas.copy_from_bbox(fig.bbox)
assert np.max(abs(t - np.arange(len(t)) / 30)) < 1 / 30
cmd = [
    "ffmpeg",
    "-loglevel",
    "error",
    "-f",
    "rawvideo",
    "-pix_fmt",
    "rgba",
    "-s",
    "1280x800",
    "-r",
    "30",
    "-i",
    "-",
    "-c:v",
    "libx264",
    "-threads",
    "4",
    "-crf",
    "17",
    "-pix_fmt",
    "yuv420p",
    "-movflags",
    "+faststart",
    str(out / "lap.mp4"),
]
with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
    for i in range(len(t)):
        canvas.restore_region(bg)
        marker.set_data(*d["Full"][i : i + 1, :2].T)
        od.set_data(*d["Odometry"][i : i + 1, :2].T)
        cursor.set_xdata([s[i], s[i]])
        label.set_text(f"{t[i]:.2f} s   /   {s[i]:.1f} m   /   Full 誤差 {d['Full_err'][i]:.1f} cm")
        for artist in [marker, od, cursor, label]:
            fig.draw_artist(artist)
        proc.stdin.write(canvas.buffer_rgba())
assert proc.returncode == 0

"""Slide-sized figures (PNG) from runs/base1_openai. No API calls."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "base1_openai"
OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(exist_ok=True)
NAVY, ORANGE, GRAY, GRID = "#13284B", "#FF5F05", "#7F8A99", "#E3E6EA"
plt.rcParams.update({"font.size": 13, "axes.edgecolor": GRAY, "axes.labelcolor": NAVY,
                     "xtick.color": NAVY, "ytick.color": NAVY, "font.family": "sans-serif"})

ck = [json.loads(l) for l in open(RUN / "stream" / "checkpoints.jsonl")]
u = [c["update"] for c in ck]
acc = [100 * c["acc_A"] for c in ck]
words = [len(c["memory"].split()) for c in ck]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.2, 4.6), sharex=True)
a1.plot(u, acc, color=NAVY, lw=2.2, marker="o", ms=3.5)
a1.set_ylabel("accuracy (%)")
a1.set_ylim(0, 105)
a2.plot(u, words, color=NAVY, lw=2.2, marker="o", ms=3.5)
a2.set_ylabel("memory (words)")
a2.set_xlabel("curator update")
a2.set_ylim(0, 3000)
for ax in (a1, a2):
    ax.grid(color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    for x in (138, 180):
        ax.axvline(x, color=ORANGE, lw=1.6, ls="--")
fig.tight_layout()
fig.savefig(OUT / "stream.png", dpi=220, facecolor="white")
print("ok")

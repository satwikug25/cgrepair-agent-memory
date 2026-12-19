"""Regenerate paper figures from runs/base1_openai (no API calls)."""
import csv, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "base1_openai"
OUT = Path(__file__).resolve().parent / "figures"
BLUE, GRAY, TXT, GRID = "#257de0", "#8c8c8c", "#191919", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRAY, "axes.labelcolor": TXT,
                     "xtick.color": TXT, "ytick.color": TXT, "font.family": "serif"})

# --- Figure 1: stream accuracy and memory size (two panels, no dual axis) ---
ck = [json.loads(l) for l in open(RUN / "stream" / "checkpoints.jsonl")]
u = [c["update"] for c in ck]
acc = [c["acc_A"] for c in ck]
words = [len(c["memory"].split()) for c in ck]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.4, 3.0), sharex=True)
a1.plot(u, acc, color=BLUE, lw=1.5, marker="o", ms=2.5)
a1.set_ylabel("accuracy on A")
a1.set_ylim(0, 1.05)
a2.plot(u, words, color=BLUE, lw=1.5, marker="o", ms=2.5)
a2.set_ylabel("memory (words)")
a2.set_xlabel("curator update")
for ax in (a1, a2):
    ax.grid(color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    for x in (138, 180):                   # large consolidation events
        ax.axvline(x, color=GRAY, lw=0.8, ls="--")
a2.set_ylim(0, 3300)

fig.tight_layout()
fig.savefig(OUT / "stream.pdf")
plt.close(fig)

# --- Figure 2: success rate vs repair cost per method ---
rows = list(csv.DictReader(open(RUN / "report" / "per_method.csv")))
names = {"no_repair": "no repair", "rollback": "rollback", "raw_episode": "raw episode",
         "full_rewrite": "full rewrite", "local_patch": "local patch (ours)",
         "local_patch_no_cex": "no counterexample", "local_patch_no_locality": "no locality"}
offs = {"no_repair": (5, -8), "rollback": (5, 3), "raw_episode": (5, 3),
        "full_rewrite": (-8, 6), "local_patch": (6, 2),
        "local_patch_no_cex": (6, -8), "local_patch_no_locality": (6, -4)}
fig, ax = plt.subplots(figsize=(3.4, 2.4))
for r in rows:
    m = r["method"]
    x, y = 100 * float(r["cost_usd"]), 100 * float(r["success_rate"])
    c = BLUE if m.startswith("local") else GRAY
    ax.scatter([x], [y], s=28, color=c, edgecolor="white", linewidth=1.5, zorder=3)
    ha = "right" if offs[m][0] < 0 else "left"
    ax.annotate(names[m], (x, y), textcoords="offset points", xytext=offs[m],
                fontsize=7, color=TXT, ha=ha)
ax.set_xlabel("repair cost per case (US cents)")
ax.set_ylabel("successful repair (%)")
ax.set_xlim(-0.6, 8.5)
ax.set_ylim(0, 60)
ax.grid(color=GRID, lw=0.6)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "cost_success.pdf")
plt.close(fig)
print("wrote", sorted(p.name for p in OUT.iterdir()))

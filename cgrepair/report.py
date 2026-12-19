"""Stage 5 — aggregate per-case results into tables and a plot.

Writes runs/<tag>/report/:
  report.md          summary, per-method table, paired comparisons, taxonomy
  per_method.csv     the per-method table
  accuracy_cost.png  old-task recovery vs repair cost (if matplotlib is installed)

Statistics are descriptive (small n): means with 95% bootstrap intervals over
cases, and paired win/tie/loss counts of local_patch against each other method.
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

METRICS = ["old_recovery", "recent_retention", "heldout_acc", "new_regressions",
           "edit_tokens", "calls", "cost_usd"]


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _boot(xs, n=2000, seed=0):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return (None, None)
    rng = random.Random(seed)
    ms = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


def _f(x, nd=3):
    return "–" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def successful_repair(row: Dict[str, Any], tol: float = 0.0) -> bool:
    """Old task recovered (>= half its C items) without losing recent gains."""
    rr, ref = row["recent_retention"], row["recent_retention_ref"]
    keeps = rr is None or ref is None or rr >= ref - tol
    return (row["old_recovery"] or 0) >= 0.5 and keeps


def build_report(run_dir: Path, cfg: Dict[str, Any]) -> str:
    rows = [json.loads(l) for l in open(run_dir / "eval" / "case_method_results.jsonl")]
    stats = json.load(open(run_dir / "cases" / "mining_stats.json"))
    tax = list(csv.DictReader(open(run_dir / "eval" / "taxonomy.csv")))
    label_of = {t["case_id"]: (t["manual_label"] or t["auto_label"]) for t in tax}
    out = run_dir / "report"
    out.mkdir(parents=True, exist_ok=True)

    by_m: Dict[str, List[Dict]] = defaultdict(list)
    for r in rows:
        by_m[r["method"]].append(r)
    methods = [m for m in cfg["repair"]["methods"] if m in by_m]

    lines = [f"# Counterexample-guided local repair — results (`{run_dir.name}`)", ""]
    lines += ["## Regression mining", "",
              f"- transitions examined: {stats['transitions']}",
              f"- transitions with a recent gain on A: {stats['transitions_with_gain']}",
              f"- candidate regressions (success at t-1, failure at t on A): "
              f"{stats['candidate_regressions']}",
              f"- confirmed after {cfg['mine'].get('confirm_repeats', 2)} extra samples: "
              f"{stats['confirmed']}",
              f"- cases used: {stats['cases_kept']}", ""]

    # per-method table
    hdr = ["method", "n", "commit%", "old_recovery [95% CI]", "recent_retention",
           "heldout_acc", "new_regr", "edit_tok", "calls", "cost $", "success%"]
    lines += ["## Per-method results on held-out set C (mean over cases)", "",
              "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    table = []
    for m in methods:
        rs = by_m[m]
        lo, hi = _boot([r["old_recovery"] for r in rs])
        commit = _mean([1.0 if r["status"] in ("committed", "n/a", "unvalidated") else 0.0
                        for r in rs])
        rec = {"method": m, "n": len(rs), "commit_rate": commit,
               **{k: _mean([r[k] for r in rs]) for k in METRICS},
               "old_recovery_lo": lo, "old_recovery_hi": hi,
               "success_rate": _mean([1.0 if successful_repair(r) else 0.0 for r in rs])}
        table.append(rec)
        lines.append("| " + " | ".join([
            m, str(len(rs)), _f(100 * commit, 0),
            f"{_f(rec['old_recovery'])} [{_f(lo)}, {_f(hi)}]",
            _f(rec["recent_retention"]), _f(rec["heldout_acc"]),
            _f(rec["new_regressions"], 2), _f(rec["edit_tokens"], 1),
            _f(rec["calls"], 1), _f(rec["cost_usd"], 4),
            _f(100 * rec["success_rate"], 0)]) + " |")
    lines += ["", "*success% = old task recovered on ≥ half its C items and recent-task "
              "accuracy not below no-repair. commit% for validated methods = share of "
              "cases where a candidate passed the acceptance rule.*", ""]
    if not table:
        lines += ["**No regression cases were mined; nothing to compare.**", ""]
        text = "\n".join(lines)
        (out / "report.md").write_text(text)
        return text
    with open(out / "per_method.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)

    # paired comparisons
    ref = "local_patch"
    if ref in by_m:
        lp = {r["case_id"]: r for r in by_m[ref]}
        lines += [f"## Paired per-case comparison: {ref} vs each method", "",
                  "| vs | old_recovery W/T/L | recent_retention W/T/L | heldout W/T/L |",
                  "|---|---|---|---|"]
        for m in methods:
            if m == ref:
                continue
            o = {r["case_id"]: r for r in by_m[m]}
            cells = []
            for k in ("old_recovery", "recent_retention", "heldout_acc"):
                w = t = l = 0
                for cid, a in lp.items():
                    if cid not in o or a[k] is None or o[cid][k] is None:
                        continue
                    d = a[k] - o[cid][k]
                    w, t, l = w + (d > 1e-9), t + (abs(d) <= 1e-9), l + (d < -1e-9)
                cells.append(f"{w}/{t}/{l}")
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines.append("")

    # taxonomy
    cnt = Counter(label_of.values())
    lines += ["## Regression mechanisms (auto-labelled; manual labels override)", "",
              "| mechanism | cases | " + " | ".join(f"{m} success%" for m in methods) + " |",
              "|---|---|" + "---|" * len(methods)]
    for lab, n in cnt.most_common():
        cells = []
        for m in methods:
            rs = [r for r in by_m[m] if label_of.get(r["case_id"]) == lab]
            cells.append(_f(100 * _mean([1.0 if successful_repair(r) else 0.0 for r in rs]), 0))
        lines.append(f"| {lab} | {n} | " + " | ".join(cells) + " |")
    lines.append("")

    _plot(table, out / "accuracy_cost.png")
    if (out / "accuracy_cost.png").exists():
        lines += ["![accuracy vs cost](accuracy_cost.png)", ""]
    text = "\n".join(lines)
    (out / "report.md").write_text(text)
    return text


def _plot(table: List[Dict], path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    stacked: Dict[tuple, int] = defaultdict(int)
    for rec in table:
        x = rec["calls"] or 0.0
        y = rec["old_recovery"] or 0.0
        ax.scatter([x], [y], s=40, color="#2a6f97" if rec["method"].startswith("local")
                   else "#8d99ae")
        key = (round(x, 1), round(y, 3))       # stack labels of coincident points
        ax.annotate(rec["method"], (x, y), textcoords="offset points",
                    xytext=(6, 4 - 11 * stacked[key]), fontsize=8)
        stacked[key] += 1
    ax.set_xlabel("LLM calls per repair (generation + validation)")
    ax.set_ylabel("old-task recovery on held-out C")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

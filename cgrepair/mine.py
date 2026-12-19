"""Stage 2 — mine and confirm regression transitions; build repair cases.

A candidate regression is a detection item x- (set A) that succeeds under
checkpoint memory M_{t-1} and fails under the next checkpoint M_t. It is
*confirmed* when `confirm_repeats` additional, independent samples (different
cache keys -> fresh model calls) agree: success every time under M_{t-1}, failure
every time under M_t. This filters flips caused by sampling noise.

Each confirmed regression becomes one case, carrying:
  * M_{t-1}, M_t and the transition's recent window (train facts consumed);
  * contrastive evidence: x-'s query, the action that succeeded under M_{t-1},
    and the action that failed under M_t;
  * old facts: facts correct on A under M_{t-1} (x-'s fact first);
  * recent facts: facts *gained* on A in this transition (wrong at t-1, right at
    t); if there are none, facts taught in the window that are right at t;
  * probe item ids in B (validation) and C (test) for those facts.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from cgrepair.memory import render_block
from cgrepair.stream import load_checkpoints
from cgrepair.world import PropWorld


def _facts_correct(results: Dict[int, Dict]) -> Dict[str, bool]:
    by = defaultdict(list)
    for r in results.values():
        by[r["fact"]].append(r["success"])
    return {f: all(v) for f, v in by.items()}


def mine_cases(cfg: Dict[str, Any], world: PropWorld, llm, run_dir: Path) -> List[Dict]:
    m = cfg["mine"]
    rows = load_checkpoints(run_dir / "stream")
    sets = world.item_sets(cfg["sets"]["detect_seed"], cfg["sets"]["validation_seeds"],
                           cfg["sets"]["test_seeds"])
    A = {it.idx: it for it in sets["A"]}
    B_by_fact, C_by_fact = defaultdict(list), defaultdict(list)
    for it in sets["B"]:
        B_by_fact[it.fact].append(it.idx)
    for it in sets["C"]:
        C_by_fact[it.fact].append(it.idx)

    reps = m.get("confirm_repeats", 2)
    rng = random.Random(m.get("seed", 0))
    candidates, cases = [], []
    stats = {"transitions": 0, "candidate_regressions": 0, "confirmed": 0,
             "transitions_with_gain": 0}

    for j in range(1, len(rows)):
        prev, cur = rows[j - 1], rows[j]
        stats["transitions"] += 1
        if prev["memory"].strip() == cur["memory"].strip():
            continue
        fp, fc = _facts_correct(prev["results_A"]), _facts_correct(cur["results_A"])
        gained = sorted(f for f in fc if fc[f] and not fp.get(f, False))
        if gained:
            stats["transitions_with_gain"] += 1
        for idx, rp in prev["results_A"].items():
            rc = cur["results_A"][idx]
            if rp["success"] and not rc["success"]:
                candidates.append((j, idx, gained))
    stats["candidate_regressions"] = len(candidates)

    agent_samples = {s: llm.fn("agent", sample=s) for s in range(1, reps + 1)}
    for j, idx, gained in candidates:
        prev, cur = rows[j - 1], rows[j]
        it = A[idx]
        with llm.tag("mine_confirm"):
            ok_prev = all(world.run_item(it, render_block(prev["memory"]), agent_samples[s])
                          ["success"] for s in range(1, reps + 1))
            fail_cur = ok_prev and all(
                not world.run_item(it, render_block(cur["memory"]), agent_samples[s])
                ["success"] for s in range(1, reps + 1))
        if not (ok_prev and fail_cur):
            continue
        stats["confirmed"] += 1

        fp, fc = _facts_correct(prev["results_A"]), _facts_correct(cur["results_A"])
        old_facts = [it.fact] + sorted(f for f in fp if fp[f] and f != it.fact)
        if gained:
            recent_facts, recent_kind = list(gained), "gained"
        else:
            taught = sorted({w["fact"] for w in cur["window"]})
            recent_facts = [f for f in taught if fc.get(f)]
            recent_kind = "taught_window"
        other_old = old_facts[1:]
        rng.shuffle(other_old)
        val_old_facts = [it.fact] + other_old[:m.get("n_old_other_facts", 6)]
        val_recent_facts = recent_facts[:m.get("n_recent_facts", 8)]

        cases.append({
            "case_id": f"t{j:03d}_i{idx}",
            "transition": j,
            "update_prev": prev["update"], "update_cur": cur["update"],
            "x_idx": idx, "fact": it.fact, "eid": it.eid, "gold_tool": it.gold_tool,
            "query": it.spec.query_text,
            "M_prev": prev["memory"], "M_cur": cur["memory"],
            "window": cur["window"],
            "evidence": {
                "query": it.spec.query_text,
                "old_action": prev["results_A"][idx]["action"],
                "old_outcome": prev["results_A"][idx]["outcome"],
                "new_action": cur["results_A"][idx]["action"],
                "new_outcome": cur["results_A"][idx]["outcome"],
            },
            "recent_kind": recent_kind,
            "old_facts": old_facts, "recent_facts": recent_facts,
            "val_old_idx": [i for f in val_old_facts for i in B_by_fact[f]],
            "val_recent_idx": [i for f in val_recent_facts for i in B_by_fact[f]],
            "test_old_idx": C_by_fact[it.fact],
            "test_recent_idx": [i for f in recent_facts for i in C_by_fact[f]],
        })

    # Spread the case budget across transitions (round-robin), deterministically.
    max_cases = m.get("max_cases", 50)
    if len(cases) > max_cases:
        by_t = defaultdict(list)
        for c in cases:
            by_t[c["transition"]].append(c)
        picked = []
        while len(picked) < max_cases:
            for t in sorted(by_t):
                if by_t[t] and len(picked) < max_cases:
                    picked.append(by_t[t].pop(0))
        cases = sorted(picked, key=lambda c: c["case_id"])
    stats["cases_kept"] = len(cases)

    out = run_dir / "cases"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "cases.jsonl", "w") as f:
        for c in cases:
            f.write(json.dumps(c) + "\n")
    with open(out / "mining_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(f"[mine] {stats}")
    return cases


def load_cases(run_dir: Path) -> List[Dict]:
    with open(run_dir / "cases" / "cases.jsonl") as f:
        return [json.loads(l) for l in f]

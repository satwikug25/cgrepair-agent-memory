"""Stage 4 — final evaluation on the held-out test set C, and error taxonomy.

For every (case, method) the committed memory is scored on all of C (which no
repair method saw). Per case and method we report:

  old_recovery      accuracy on C items of the regressed fact x-
  recent_retention  accuracy on C items of the case's recent facts
  heldout_acc       accuracy on all of C (or on old+recent items plus a fixed
                    random sample of `final.heldout_sample` others, to save cost)
  new_regressions   C items right under M_t but wrong under the repaired memory
                    (items of the regressed fact excluded)
  edit_tokens / edit_norm   token-level change vs M_t
  calls / cost_usd  inference spent by the repair itself (generation + validation)

Taxonomy. Because PropWorld's rule table is known, each regression is labelled
automatically by inspecting M_{t-1} and M_t for the regressed fact
(env token E, property value v, correct tool T):

  retrieval_failure  M_t still states v -> T for E, yet the agent fails
  faulty_procedure   M_{t-1} stated v -> T; M_t states v -> another tool for E
  misgrouping        M_t attributes v -> T (or E's rule) to a different env token,
                     or merges E's entry with another env's
  lost_condition     M_{t-1} stated v -> T; M_t no longer mentions v for E
  other              anything else (e.g. M_{t-1} never stated it explicitly)

The labels are heuristic text matches; `taxonomy.csv` is written so a sample can
be hand-checked, as the proposal plans.
"""

from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List

from cgrepair.memory import edit_size, render_block, split_clauses
from cgrepair.world import PropWorld, accuracy


def evaluate_all(cfg: Dict[str, Any], world: PropWorld, llm, run_dir: Path,
                 cases: List[Dict], repairs: List[Dict]) -> List[Dict]:
    sets = world.item_sets(cfg["sets"]["detect_seed"], cfg["sets"]["validation_seeds"],
                           cfg["sets"]["test_seeds"])
    C = sets["C"]
    agent = llm.fn("agent")
    workers = cfg.get("workers", 8)
    by_case = {c["case_id"]: c for c in cases}
    rows = []
    mem_results: Dict[Any, Dict[int, Dict]] = {}

    # Optional cost control: score each case on its old/recent C items plus a
    # fixed random sample of the rest (same sample for every method of a case).
    k = cfg.get("final", {}).get("heldout_sample")

    def items_for(case):
        keep = set(case["test_old_idx"]) | set(case["test_recent_idx"])
        if k is None:
            return C
        rest = [it.idx for it in C if it.idx not in keep]
        random.Random(case["case_id"]).shuffle(rest)
        keep |= set(rest[:k])
        return [it for it in C if it.idx in keep]

    def score(mem: str, items):
        key = (mem, tuple(it.idx for it in items))
        if key not in mem_results:
            # results for a memory are reused across cases when the item set matches;
            # the LLM cache makes overlapping items free anyway
            with llm.tag("final_eval"):
                mem_results[key] = world.evaluate(render_block(mem), items, agent, workers)
        return mem_results[key]

    for r in repairs:
        case = by_case[r["case_id"]]
        items = items_for(case)
        ref = score(case["M_cur"], items)
        res = score(r["memory"], items)
        old_idx = set(case["test_old_idx"])
        new_reg = sum(1 for i, x in ref.items()
                      if i not in old_idx and x["success"] and not res[i]["success"])
        es = edit_size(case["M_cur"], r["memory"])
        rows.append({
            "case_id": r["case_id"], "method": r["method"], "status": r["status"],
            "transition": case["transition"], "recent_kind": case["recent_kind"],
            "old_recovery": accuracy(res, case["test_old_idx"]),
            "recent_retention": accuracy(res, case["test_recent_idx"]),
            "recent_retention_ref": accuracy(ref, case["test_recent_idx"]),
            "heldout_acc": accuracy(res),
            "heldout_acc_ref": accuracy(ref),
            "new_regressions": new_reg,
            "edit_tokens": es["changed_tokens"], "edit_norm": es["normalized"],
            "calls": r["usage"].get("calls", 0.0),
            "input_tokens": r["usage"].get("input_tokens", 0.0),
            "output_tokens": r["usage"].get("output_tokens", 0.0),
            "cost_usd": r["usage"].get("cost_usd", 0.0),
            "memory_words": len(r["memory"].split()),
        })
    out = run_dir / "eval"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "case_method_results.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    write_taxonomy(world, cases, out / "taxonomy.csv")
    return rows


# ---------------------------------------------------------------- taxonomy -- #
def _states(clause: str, value: str, tool: str, window: int = 60) -> bool:
    for m in re.finditer(re.escape(value), clause):
        if tool in clause[m.end(): m.end() + window]:
            return True
    return False


def _clauses_with(mem: str, token: str) -> List[str]:
    return [c for c in split_clauses(mem) if token in c]


def label_regression(case: Dict[str, Any], facts: Dict[str, Dict[str, str]]) -> str:
    f = facts[case["fact"]]
    E, v, T = f["eid"], f["value"], f["tool"]
    other_eids = {x["eid"] for x in facts.values()} - {E}
    prev_e, cur_e = _clauses_with(case["M_prev"], E), _clauses_with(case["M_cur"], E)
    prev_ok = any(_states(c, v, T) for c in prev_e)
    cur_ok = any(_states(c, v, T) for c in cur_e)
    if cur_ok:
        return "retrieval_failure"
    cur_mentions_v = any(v in c for c in cur_e)
    if prev_ok and cur_mentions_v:
        return "faulty_procedure"
    misattributed = any(_states(c, v, T) and E not in c
                        for c in split_clauses(case["M_cur"]) if v in c)
    merged = any(any(o in c for o in other_eids) for c in cur_e) and \
        not any(any(o in c for o in other_eids) for c in prev_e)
    if misattributed or merged:
        return "misgrouping"
    if prev_ok and not cur_mentions_v:
        return "lost_condition"
    return "other"


def write_taxonomy(world: PropWorld, cases: List[Dict], path: Path) -> None:
    facts = world.all_facts()
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "transition", "fact", "gold_tool", "old_action",
                    "new_action", "auto_label", "manual_label"])
        for c in cases:
            w.writerow([c["case_id"], c["transition"], c["fact"], c["gold_tool"],
                        c["evidence"]["old_action"], c["evidence"]["new_action"],
                        label_regression(c, facts), ""])

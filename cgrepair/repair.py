"""Stage 3 — repair methods, candidate validation, and the acceptance rule.

Methods (all receive the same case; LLM backbone fixed by config):

  no_repair            keep M_t.
  rollback             restore M_{t-1}.
  raw_episode          M_t + the earlier successful episode appended verbatim
                       (retrieval of the raw episode; no LLM call).
  full_rewrite         LLM rewrites the whole memory from the counterexample
                       (and, by default, M_{t-1} too, so it sees the same
                       evidence as local_patch). K samples, validated.
  local_patch          OURS. Diff M_{t-1} vs M_t at clause level, rank changed
                       clauses by relevance to the counterexample, ask the LLM
                       for a minimal edit to ONE clause at a time; everything
                       else is copied verbatim in code. K candidates, validated.
  local_patch_no_cex   ablation: same, but no counterexample (only the diff).
  local_patch_no_locality
                       ablation: same evidence and diff pointers, but the LLM
                       may edit the whole memory.

Validation. Each candidate M~ is scored on probe items from set B:
  J(M~) = A_old(M~) + lambda * A_recent(M~) - beta * EditSize(M~, M_t)
and committed only under the pre-registered acceptance rule:
  A_old(M~) > A_old(M_t)  and  A_recent(M~) >= A_recent(M_t) - eps
(the recent check is skipped when the case has no recent probes). Among accepted
candidates the highest J wins (ties: smaller edit). If none is accepted the
method returns M_t unchanged (status "rejected").
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from cgrepair.memory import diff_clauses, edit_size, join_clauses, render_block, split_clauses
from cgrepair.world import PropWorld, accuracy

METHODS = ["no_repair", "rollback", "raw_episode", "full_rewrite", "local_patch",
           "local_patch_no_cex", "local_patch_no_locality"]

# ------------------------------------------------------------------ prompts -- #
_EVIDENCE = """## COUNTEREXAMPLE (a task that regressed after the update)
Task: {query}
Under the PREVIOUS memory the agent answered: {old_action} -> {old_outcome}
Under the CURRENT memory the agent answered: {new_action} -> {new_outcome}
"""

LOCAL_PATCH_PROMPT = """You are repairing ONE clause of an agent's procedural memory (a cheatsheet of rules).

A recent memory update improved some tasks but broke a task that used to succeed. Propose a MINIMAL edit to the TARGET CLAUSE so that the broken task would succeed again, without changing what the clause says about anything else. Everything outside the target clause is kept exactly as it is; it is shown only for context.

## FULL CURRENT MEMORY (read-only context)
{memory}

## TARGET CLAUSE (current version)
{target}

## THE SAME PART OF THE MEMORY BEFORE THE UPDATE
{previous}

{evidence}
## INSTRUCTIONS
- Change as few words as possible; keep the clause's format (tags, Count line).
- Keep all information that is unrelated to the broken task.
- If the target clause is "(none)", write a short clause to insert at that position.
- If the clause should simply be removed, output an empty patched clause.

Output only:
<patched_clause>
...
</patched_clause>
"""

LOCAL_NO_LOCALITY_PROMPT = """You are repairing an agent's procedural memory (a cheatsheet of rules).

A recent memory update improved some tasks but broke a task that used to succeed. Make MINIMAL edits so that the broken task would succeed again while keeping everything else the update learned. You may edit any part of the memory.

## CURRENT MEMORY
{memory}

## CLAUSES CHANGED BY THE UPDATE (before -> after)
{changes}

{evidence}
Output the complete repaired memory inside <cheatsheet> ... </cheatsheet>.
"""

FULL_REWRITE_PROMPT = """You maintain an agent's procedural memory (a cheatsheet of rules).

A recent memory update improved some tasks but broke a task that used to succeed. Rewrite the memory so that the broken task would succeed again while preserving everything else that is useful.
{previous_block}
## CURRENT MEMORY
{memory}

{evidence}
Output the complete new memory inside <cheatsheet> ... </cheatsheet>.
"""


def _ev(case: Dict[str, Any]) -> str:
    return _EVIDENCE.format(**case["evidence"])


def _extract(tag: str, text: str) -> Optional[str]:
    m = re.search(rf"<{tag}>(.*?)</{tag}>", text or "", re.DOTALL | re.IGNORECASE)
    return m.group(1).strip("\n") if m else None


def _h(text: str) -> str:
    return hashlib.sha1((text or "").encode()).hexdigest()[:10]


# --------------------------------------------------------- local candidates -- #
def candidate_clauses(case: Dict[str, Any], use_cex: bool = True, k: int = 3
                      ) -> List[Dict[str, Any]]:
    """Changed clauses of M_t (and deletion sites), ranked by relevance to the
    counterexample. Each candidate names a span of M_t's clause list to replace."""
    oc, nc, changes = diff_clauses(case["M_prev"], case["M_cur"])
    cands = []
    for ch in changes:
        i1, i2 = ch["old"]
        j1, j2 = ch["new"]
        previous = join_clauses(oc[i1:i2]).strip() or "(none: this clause is new)"
        if ch["op"] in ("replace", "insert"):
            for j in range(j1, j2):
                if nc[j].strip():
                    cands.append({"span": (j, j + 1), "target": nc[j],
                                  "previous": previous, "op": ch["op"]})
        else:  # delete: offer re-insertion at j1
            cands.append({"span": (j1, j1), "target": "(none)",
                          "previous": previous, "op": "delete"})
    if not cands:
        # memory text identical at clause level; fall back to clauses that
        # mention the env token (no locality signal available)
        for j, c in enumerate(nc):
            if case["eid"] in c:
                cands.append({"span": (j, j + 1), "target": c,
                              "previous": "(unchanged)", "op": "fallback"})
    if use_cex:
        ev = case["evidence"]
        tools = set(re.findall(r"craft\((\w+)", ev["old_action"] + " " + ev["new_action"]))
        qtok = set(case["query"].split()[1:])

        def score(c):
            txt = c["target"] + " " + c["previous"]
            s = 4.0 * (case["eid"] in txt)
            s += 2.0 * sum(t in txt for t in tools)
            s += 0.5 * sum(t in txt for t in qtok)
            s += 1.0 * (c["op"] == "delete")
            return s
        cands.sort(key=score, reverse=True)
    else:
        # without the counterexample we can only prefer the largest changes
        cands.sort(key=lambda c: -len(c["previous"]) - len(c["target"]))
    return cands[:k]


def apply_patch(case: Dict[str, Any], cand: Dict[str, Any], patched: str) -> str:
    nc = split_clauses(case["M_cur"])
    j1, j2 = cand["span"]
    new = nc[:j1] + ([patched] if patched.strip() else []) + nc[j2:]
    return join_clauses(new)


# ------------------------------------------------------------------ methods -- #
def gen_candidates(method: str, case: Dict[str, Any], llm, cfg: Dict[str, Any]
                   ) -> List[Dict[str, Any]]:
    """Return a list of {memory, meta} candidates (before validation)."""
    rc = cfg["repair"]
    K = rc.get("k_candidates", 3)
    if method == "no_repair":
        return [{"memory": case["M_cur"], "meta": {}}]
    if method == "rollback":
        return [{"memory": case["M_prev"], "meta": {}}]
    if method == "raw_episode":
        ev = case["evidence"]
        note = (f"\nPAST SUCCESSFUL EPISODE (verbatim): {ev['query']} -> "
                f"{ev['old_action']} -> {ev['old_outcome']}")
        return [{"memory": case["M_cur"].rstrip() + "\n" + note, "meta": {}}]

    out = []
    if method in ("local_patch", "local_patch_no_cex"):
        use_cex = method == "local_patch"
        for ci, cand in enumerate(candidate_clauses(case, use_cex=use_cex, k=K)):
            prompt = LOCAL_PATCH_PROMPT.format(
                memory=case["M_cur"], target=cand["target"], previous=cand["previous"],
                evidence=_ev(case) if use_cex else
                "## NOTE\nA task regressed after this update; no further details are available.\n")
            resp = llm.call(prompt, role="repair", sample=0)
            patched = _extract("patched_clause", resp)
            if patched is None:
                continue
            out.append({"memory": apply_patch(case, cand, patched),
                        "meta": {"clause_rank": ci, "op": cand["op"],
                                 "span": list(cand["span"]),
                                 "target": cand["target"], "patched": patched}})
        return out
    if method == "local_patch_no_locality":
        oc, nc, changes = diff_clauses(case["M_prev"], case["M_cur"])
        chs = "\n".join(
            f"- BEFORE: {join_clauses(oc[c['old'][0]:c['old'][1]]).strip() or '(none)'}\n"
            f"  AFTER:  {join_clauses(nc[c['new'][0]:c['new'][1]]).strip() or '(deleted)'}"
            for c in changes) or "(no clause-level changes)"
        prompt = LOCAL_NO_LOCALITY_PROMPT.format(memory=case["M_cur"], changes=chs,
                                                 evidence=_ev(case))
        for s in range(K):
            mem = _extract("cheatsheet", llm.call(prompt, role="repair", sample=s))
            if mem is not None:
                out.append({"memory": mem.strip(), "meta": {"sample": s}})
        return out
    if method == "full_rewrite":
        prev = ""
        if rc.get("full_rewrite_sees_prev", True):
            prev = f"\n## MEMORY BEFORE THE UPDATE\n{case['M_prev']}\n"
        prompt = FULL_REWRITE_PROMPT.format(previous_block=prev, memory=case["M_cur"],
                                            evidence=_ev(case))
        for s in range(K):
            mem = _extract("cheatsheet", llm.call(prompt, role="repair", sample=s))
            if mem is not None:
                out.append({"memory": mem.strip(), "meta": {"sample": s}})
        return out
    raise ValueError(method)


VALIDATED = {"full_rewrite", "local_patch", "local_patch_no_cex", "local_patch_no_locality"}


def repair_case(method: str, case: Dict[str, Any], world: PropWorld, B_items, llm,
                cfg: Dict[str, Any], baseline_val: Dict[int, Dict]) -> Dict[str, Any]:
    rc = cfg["repair"]
    agent = llm.fn("agent")
    workers = cfg.get("workers", 8)
    before = json.dumps(llm.usage.get(f"repair:{method}", {}))
    with llm.tag(f"repair:{method}"):
        cands = gen_candidates(method, case, llm, cfg)
        result = {"case_id": case["case_id"], "method": method, "n_candidates": len(cands)}
        if method not in VALIDATED or not rc.get("validate", True):
            mem = cands[0]["memory"] if cands else case["M_cur"]
            result.update(status="n/a" if method not in VALIDATED else "unvalidated",
                          memory=mem, candidates=[{**c["meta"], "hash": _h(c["memory"])}
                                                  for c in cands])
        else:
            probe_idx = case["val_old_idx"] + case["val_recent_idx"]
            probes = [B_items[i] for i in dict.fromkeys(probe_idx)]
            lam, beta, eps = rc.get("lambda", 1.0), rc.get("beta", 0.5), rc.get("eps", 0.1)
            base_old = accuracy(baseline_val, case["val_old_idx"]) or 0.0
            base_rec = accuracy(baseline_val, case["val_recent_idx"])
            scored = []
            for c in cands:
                res = world.evaluate(render_block(c["memory"]), probes, agent, workers)
                a_old = accuracy(res, case["val_old_idx"]) or 0.0
                a_rec = accuracy(res, case["val_recent_idx"])
                es = edit_size(case["M_cur"], c["memory"])
                J = a_old + lam * (a_rec or 0.0) - beta * es["normalized"]
                ok = a_old > base_old and (base_rec is None or a_rec is None
                                           or a_rec >= base_rec - eps)
                scored.append({**c["meta"], "hash": _h(c["memory"]), "val_old": a_old,
                               "val_recent": a_rec, "edit": es, "J": J, "accepted": ok,
                               "_memory": c["memory"]})
            acc = [s for s in scored if s["accepted"]]
            acc.sort(key=lambda s: (-s["J"], s["edit"]["changed_tokens"]))
            if acc:
                result.update(status="committed", memory=acc[0]["_memory"],
                              chosen=acc[0]["hash"])
            else:
                result.update(status="rejected", memory=case["M_cur"], chosen=None)
            result["val_baseline"] = {"old": base_old, "recent": base_rec}
            for s in scored:
                s.pop("_memory")
            result["candidates"] = scored
    after = llm.usage.get(f"repair:{method}", {})
    result["usage"] = _usage_delta(json.loads(before), json.loads(json.dumps(after)))
    return result


def _usage_delta(before: Dict, after: Dict) -> Dict[str, float]:
    tot: Dict[str, float] = {}
    for role, ctr in after.items():
        for k, v in ctr.items():
            tot[k] = tot.get(k, 0.0) + v - before.get(role, {}).get(k, 0.0)
    return tot


def run_repairs(cfg: Dict[str, Any], world: PropWorld, llm, run_dir: Path,
                cases: List[Dict[str, Any]], methods: List[str]) -> List[Dict]:
    sets = world.item_sets(cfg["sets"]["detect_seed"], cfg["sets"]["validation_seeds"],
                           cfg["sets"]["test_seeds"])
    B_items = {it.idx: it for it in sets["B"]}
    agent = llm.fn("agent")
    out_path = run_dir / "repairs" / "repairs.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for n, case in enumerate(cases, 1):
        probe_idx = list(dict.fromkeys(case["val_old_idx"] + case["val_recent_idx"]))
        with llm.tag("repair_baseline"):
            baseline_val = world.evaluate(render_block(case["M_cur"]),
                                          [B_items[i] for i in probe_idx], agent,
                                          cfg.get("workers", 8))
        for method in methods:
            r = repair_case(method, case, world, B_items, llm, cfg, baseline_val)
            results.append(r)
            print(f"[repair] case {n}/{len(cases)} {case['case_id']} {method:24s} "
                  f"status={r['status']:10s} cands={r['n_candidates']} "
                  f"calls={r['usage'].get('calls', 0):.0f}", flush=True)
    with open(out_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    return results


def load_repairs(run_dir: Path) -> List[Dict]:
    with open(run_dir / "repairs" / "repairs.jsonl") as f:
        return [json.loads(l) for l in f]

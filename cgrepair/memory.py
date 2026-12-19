"""Procedural memory: the Dynamic Cheatsheet curator, clause parsing and diffs.

The memory under study is the released Dynamic Cheatsheet with ground-truth
feeding (`controller.methods.DCGroundTruthMemory`, "dc_gt"). DC rewrites the
whole cheatsheet at every update, which is exactly the setting where useful
content can be silently dropped or merged.

A *clause* is one `<memory_item> ... </memory_item>` block (plus the
`** Count:` line DC writes after it), or a single non-blank line outside such
blocks. `split_clauses` / `join_clauses` round-trip a cheatsheet.
"""

from __future__ import annotations

import difflib
import re
from typing import Any, Dict, List, Tuple

from cgrepair.world import install_paths


# ------------------------------------------------------------------ curator -- #
class DCCurator:
    """Thin wrapper around agentmem's DCGroundTruthMemory, curating per batch of
    oracle episodes exactly as the native PropWorld runner does
    (`synthesize_batch_outcome`, batch size 4 in Base-1)."""

    def __init__(self, world, word_cap: int = 900, gt: bool = True):
        install_paths()
        from controller.methods import DCGroundTruthMemory, DCMemory
        self.m = DCGroundTruthMemory(word_cap=word_cap) if gt else DCMemory(word_cap=word_cap)
        self.world = world

    def init_state(self) -> Dict[str, Any]:
        return self.m.init_state()

    def update(self, state: Dict[str, Any], batch_items, llm_fn) -> Dict[str, Any]:
        W, B = self.world.W, self.world.B
        trajs = [B.oracle_rollout(self.world.world, it.eid, it.item) for it in batch_items]
        outcome = B.synthesize_batch_outcome(self.world.world, trajs, True)
        return self.m.curate(state, outcome, llm_fn)

    def render(self, memory_text: str) -> str:
        """The block injected into the agent prompt (DC's own wrapper)."""
        return self.m._render_cheatsheet_block({"cheatsheet": memory_text or "(empty)"})


def render_block(memory_text: str) -> str:
    """Same text as DCMemory._render_cheatsheet_block, without needing a world."""
    cs = (memory_text or "").strip()
    if not cs or cs == "(empty)":
        return ""
    return ("You have a cheatsheet of rules and strategies learned from "
            "previous, similar questions. Use it if relevant; it is not "
            "guaranteed complete or correct.\n\n"
            f"<cheatsheet>\n{cs}\n</cheatsheet>\n\n")


# ------------------------------------------------------------------ clauses -- #
def split_clauses(text: str) -> List[str]:
    lines = (text or "").split("\n")
    out: List[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if "<memory_item>" in line and "</memory_item>" not in line:
            block = [line]
            i += 1
            while i < len(lines) and "</memory_item>" not in lines[i]:
                block.append(lines[i])
                i += 1
            if i < len(lines):
                block.append(lines[i])
                i += 1
            if i < len(lines) and lines[i].strip().startswith("** Count"):
                block.append(lines[i])
                i += 1
            out.append("\n".join(block))
            continue
        if "</memory_item>" in line and i + 1 < len(lines) \
                and lines[i + 1].strip().startswith("** Count"):
            out.append(line + "\n" + lines[i + 1])
            i += 2
            continue
        out.append(line)
        i += 1
    return out


def join_clauses(clauses: List[str]) -> str:
    return "\n".join(clauses)


def _norm(c: str) -> str:
    # usage counters churn every update; don't let them count as a change
    return re.sub(r"\*\* Count:\s*\d+", "** Count: N", c).strip()


def diff_clauses(old: str, new: str) -> Tuple[List[str], List[str], List[Dict[str, Any]]]:
    """Clause-level diff. Returns (old_clauses, new_clauses, changes) where each
    change is {op: replace|insert|delete, old: (i1,i2), new: (j1,j2)}."""
    oc, nc = split_clauses(old), split_clauses(new)
    sm = difflib.SequenceMatcher(None, [_norm(c) for c in oc], [_norm(c) for c in nc],
                                 autojunk=False)
    changes = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        if all(not oc[i].strip() for i in range(i1, i2)) and \
                all(not nc[j].strip() for j in range(j1, j2)):
            continue
        changes.append({"op": op, "old": (i1, i2), "new": (j1, j2)})
    return oc, nc, changes


# ---------------------------------------------------------------- edit size -- #
def edit_size(a: str, b: str) -> Dict[str, float]:
    """Token-level change from a to b. `changed_tokens` counts the tokens touched
    (max of removed/added per differing span); `normalized` divides by len(a)."""
    ta, tb = (a or "").split(), (b or "").split()
    sm = difflib.SequenceMatcher(None, ta, tb, autojunk=False)
    changed = 0
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op != "equal":
            changed += max(i2 - i1, j2 - j1)
    return {"changed_tokens": changed,
            "normalized": changed / max(1, len(ta))}

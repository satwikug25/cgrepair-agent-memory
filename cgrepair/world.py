"""PropWorld (from Memory-Collapse-Eval) wrapped for regression mining and repair.

We reuse the released environment code unchanged: `bench.envs.propworld.PropWorldEnv`
for world construction, the train stream and the agent episode loop, and the
agentmem kernel (`envs.propworld.world`, `world_bridge`) for item sets and
teaching text.

Item sets (all coverage-complete over the world's facts, built with different
seeds, and de-duplicated so no item appears in two sets):

  A  detection   the paper's fixed eval set (eval_seed 7777 in Base-1). Used to
                 score every checkpoint and to find regressions.
  B  validation  `validation_seeds` (default 2 items per fact). Repair candidates
                 are scored on B to decide whether to commit them.
  C  test        `test_seeds` (default 2 items per fact). Only used for the final
                 reported numbers; never seen by any repair method.

A *fact* is one hidden rule entry. Base-1 uses only `look` envs, so a fact is
(env token, relevant property, value) -> tool, and every episode tests exactly
one fact.
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[1] / "third_party" / "Memory-Collapse-Eval"


def install_paths() -> None:
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from bench import paths
    paths.install()


@dataclass
class Item:
    set_name: str           # "A" | "B" | "C" | "train"
    idx: int
    eid: str
    item: Dict[str, str]
    fact: str               # "eid|prop=value"
    gold_tool: str
    spec: Any               # bench EpisodeSpec

    def key(self) -> Tuple:
        return (self.eid, tuple(sorted(self.item.items())))


class PropWorld:
    def __init__(self, params: Dict[str, Any], *, seed: int = 0):
        install_paths()
        from bench.envs.propworld import PropWorldEnv
        from envs.propworld import env as E
        from envs.propworld import world as W
        from envs.propworld import world_bridge as B
        self.W, self.B, self.E = W, B, E
        self.params = dict(params)
        self.env = PropWorldEnv(**self.params)
        self.env.kind = "crafting"
        self.env.reset(seed=seed, config={})
        self.world = self.env._world
        for r in self.world.rules:
            if r.op not in ("look", "infer"):
                raise ValueError(
                    "cgrepair supports single-fact worlds (look/infer ops, e.g. "
                    f"Base-1); found op {r.op!r}")
        self.legend = self.env.env_context["ground_truth_legend"]

    # --------------------------------------------------------------- facts -- #
    def fact_of(self, eid: str, item: Dict[str, str]) -> Tuple[str, str]:
        r = self.world.eid_to_rule[eid]
        v = item[r.rel_prop]
        return f"{eid}|{r.rel_prop}={v}", r.table[v]

    def all_facts(self) -> Dict[str, Dict[str, str]]:
        out = {}
        for r in self.world.rules:
            for v, tool in r.table.items():
                out[f"{r.eid}|{r.rel_prop}={v}"] = {
                    "eid": r.eid, "prop": r.rel_prop, "value": v, "tool": tool}
        return out

    def _mk(self, set_name: str, idx: int, eid: str, item: Dict[str, str]) -> Item:
        spec = self.env._make_spec(idx, eid, item, True)
        fact, tool = self.fact_of(eid, item)
        return Item(set_name, idx, eid, dict(item), fact, tool, spec)

    # ---------------------------------------------------------- item sets -- #
    def train_stream(self, n_train: int, n_epochs: int) -> List[Item]:
        train, _ = self.env.build_streams(n_train=n_train, n_epochs=n_epochs,
                                          n_test=None, n_test_per_rule=None)
        return [self._mk("train", i, s.meta["eid"], s.meta["item"])
                for i, s in enumerate(train)]

    def item_sets(self, detect_seed: int, validation_seeds: List[int],
                  test_seeds: List[int]) -> Dict[str, List[Item]]:
        self.E.VALUE_DOMAIN = self.env._value_domain
        seen = set()
        sets: Dict[str, List[Item]] = {}
        base = {"A": 10_000, "B": 20_000, "C": 30_000}
        for name, seeds in (("A", [detect_seed]), ("B", validation_seeds),
                            ("C", test_seeds)):
            items: List[Item] = []
            for s in seeds:
                for eid, item in self.W.build_fixed_eval_set(self.world, seed=s):
                    it = self._mk(name, base[name] + len(items), eid, item)
                    if it.key() in seen:
                        continue
                    seen.add(it.key())
                    items.append(it)
            sets[name] = items
        return sets

    # --------------------------------------------------------- evaluation -- #
    def run_item(self, it: Item, memory_block: str, agent) -> Dict[str, Any]:
        rec = self.env.score_episode(it.spec, agent, memory_block)
        action = rec.trajectory[0]["action"] if rec.trajectory else ""
        return {"idx": it.idx, "fact": it.fact, "success": bool(rec.success),
                "action": action,
                "outcome": rec.trajectory[0]["outcome"] if rec.trajectory else ""}

    def evaluate(self, memory_block: str, items: List[Item], agent,
                 workers: int = 8) -> Dict[int, Dict[str, Any]]:
        if workers <= 1:
            res = [self.run_item(it, memory_block, agent) for it in items]
        else:
            with ThreadPoolExecutor(workers) as ex:
                res = list(ex.map(lambda it: self.run_item(it, memory_block, agent),
                                  items))
        return {r["idx"]: r for r in res}


def accuracy(results: Dict[int, Dict[str, Any]], idxs: Optional[List[int]] = None
             ) -> Optional[float]:
    keys = list(results) if idxs is None else [i for i in idxs if i in results]
    if not keys:
        return None
    return sum(results[i]["success"] for i in keys) / len(keys)

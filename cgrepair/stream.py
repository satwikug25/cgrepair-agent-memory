"""Stage 1 — run a continually updated memory and score it at every checkpoint.

The DC (ground-truth-fed) curator consumes the Base-1 train stream in batches of
`batch_size` oracle episodes; each curate call is one *update*. Every
`eval_every_updates` updates the memory is frozen and scored on detection set A.

Output (runs/<tag>/stream/checkpoints.jsonl), one row per checkpoint j:
  ckpt, update, n_episodes, memory, acc_A,
  results_A   {item idx -> {fact, success, action, outcome}}
  window      train items consumed since checkpoint j-1 (eid, fact)

Checkpoint 0 is the empty memory. Re-running is cheap: every LLM call is cached.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from cgrepair.memory import DCCurator, render_block
from cgrepair.world import PropWorld, accuracy


def run_stream(cfg: Dict[str, Any], world: PropWorld, llm, out_dir: Path) -> List[Dict]:
    s = cfg["stream"]
    out_dir.mkdir(parents=True, exist_ok=True)
    train = world.train_stream(s["n_train"], s["n_epochs"])
    sets = world.item_sets(cfg["sets"]["detect_seed"], cfg["sets"]["validation_seeds"],
                           cfg["sets"]["test_seeds"])
    A = sets["A"]
    curator = DCCurator(world, word_cap=s.get("word_cap", 900), gt=s.get("gt", True))
    agent = llm.fn("agent")
    curate_fn = llm.fn("curator")
    workers = cfg.get("workers", 8)
    bs = s.get("batch_size", 4)
    every = s.get("eval_every_updates", 6)
    max_updates = s.get("max_updates")

    path = out_dir / "checkpoints.jsonl"
    rows: List[Dict] = []

    def checkpoint(j: int, update: int, n_eps: int, memory: str, window):
        with llm.tag("stream_eval"):
            res = world.evaluate(render_block(memory), A, agent, workers)
        row = {"ckpt": j, "update": update, "n_episodes": n_eps, "memory": memory,
               "acc_A": accuracy(res), "results_A": res, "window": window}
        rows.append(row)
        print(f"[stream] ckpt {j:3d} update {update:4d} eps {n_eps:4d} "
              f"acc_A={row['acc_A']:.3f} mem_words={len(memory.split())}", flush=True)

    state = curator.init_state()
    checkpoint(0, 0, 0, "", [])
    window: List[Dict[str, str]] = []
    update = 0
    for b0 in range(0, len(train), bs):
        batch = train[b0:b0 + bs]
        with llm.tag("stream_curate"):
            state = curator.update(state, batch, curate_fn)
        update += 1
        window.extend({"eid": it.eid, "fact": it.fact} for it in batch)
        if update % every == 0 or b0 + bs >= len(train):
            mem = state.get("cheatsheet", "")
            checkpoint(len(rows), update, b0 + len(batch),
                       "" if mem.strip() == "(empty)" else mem, window)
            window = []
        if max_updates and update >= max_updates:
            break

    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(out_dir / "item_sets.json", "w") as f:
        json.dump({k: [{"idx": it.idx, "eid": it.eid, "item": it.item,
                        "fact": it.fact, "gold_tool": it.gold_tool} for it in v]
                   for k, v in sets.items()}, f, indent=1)
    with open(out_dir / "legend.txt", "w") as f:
        f.write(world.legend + "\n")
    return rows


def load_checkpoints(out_dir: Path) -> List[Dict]:
    rows = []
    with open(out_dir / "checkpoints.jsonl") as f:
        for line in f:
            r = json.loads(line)
            r["results_A"] = {int(k): v for k, v in r["results_A"].items()}
            rows.append(r)
    return rows

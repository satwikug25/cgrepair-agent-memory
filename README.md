# Counterexample-Guided Local Repair of Continually Updated Agent Memories

CS 598 course project (Satwik Mallajosyula, Tejna Dasari). This repository implements the
proposal end to end on top of the released **Memory-Collapse-Eval** framework
(Zhang et al., 2026, arXiv:2605.12978), vendored at `third_party/Memory-Collapse-Eval`
(commit `adf347f`, MIT / CC BY 4.0).

## What it does

1. **Stream** (`cgrepair/stream.py`). Runs a continually updated procedural memory on
   PropWorld Base-1: 8 env tokens × 8 values = 64 hidden facts, 768 oracle episodes,
   curated in batches of 4 (192 updates). The memory is the released Dynamic Cheatsheet
   curator with ground-truth feeding (`dc_gt`), which rewrites the whole cheatsheet at
   every update. Every 6 updates the memory is frozen and scored on detection set **A**,
   giving 33 checkpoints.
2. **Mine** (`cgrepair/mine.py`). A regression is an A item that succeeds at checkpoint
   t-1 and fails at t. It counts as confirmed only when 2 more independent samples agree.
   Each confirmed regression becomes a case that carries M_{t-1}, M_t, the contrastive
   evidence (the action that succeeded before, the action that fails now), the old facts,
   and the recent facts gained in that transition.
3. **Repair** (`cgrepair/repair.py`). Seven conditions, all on the same backbone and the
   same evidence:

   | method | what it does | LLM? |
   |---|---|---|
   | `no_repair` | keep M_t | – |
   | `rollback` | restore M_{t-1} | – |
   | `raw_episode` | M_t + the earlier successful episode appended verbatim | – |
   | `full_rewrite` | rewrite the whole memory from the counterexample (also sees M_{t-1}) | K=3 samples |
   | **`local_patch`** | diff M_{t-1}/M_t by clause, rank changed clauses by relevance to the counterexample, minimal edit to **one** clause; the rest is copied verbatim in code | ≤3 clauses |
   | `local_patch_no_cex` | ablation: no counterexample | ≤3 clauses |
   | `local_patch_no_locality` | ablation: same evidence, but may edit anywhere | K=3 samples |

   All LLM methods go through the same validation on set **B** using
   J = Â_old + λ·Â_recent − β·EditSize (Eq. 1). A candidate is committed only if
   Â_old > Â_old(M_t) **and** Â_recent ≥ Â_recent(M_t) − ε. Otherwise M_t is kept.
4. **Evaluate** (`cgrepair/evaluate.py`). Every committed memory is scored on the held-out
   test set **C**, which no repair method sees. Metrics: old-task recovery, recent-task
   retention, held-out accuracy, new regressions, edit tokens, LLM calls, and $ cost. It
   also auto-labels each regression's mechanism from the known rule table: lost
   condition, misgrouping, faulty procedure, retrieval failure, or other. The labels go to
   `taxonomy.csv`, which has a `manual_label` column for hand-checking a sample.
5. **Report** (`cgrepair/report.py`). Writes per-method means with bootstrap 95% CIs,
   paired per-case win/tie/loss for `local_patch` against every other method, results
   broken down by mechanism, and an accuracy-vs-cost plot.

Sets A/B/C are coverage-complete over the 64 facts, built from different seeds, and
de-duplicated so they share no item. A is the paper's own fixed eval set (seed 7777).

## Setup

```bash
uv venv --python 3.11 .venv          # the harness needs Python >= 3.10
uv pip install -p .venv -e "third_party/Memory-Collapse-Eval[dev,anthropic]" matplotlib
.venv/bin/python -m pytest tests -q  # offline: 6 tests, fake model, ~2 s
```

## Running

```bash
# Free dry run of the whole pipeline with a scripted fake model (numbers are meaningless):
.venv/bin/python -m cgrepair all --config configs/smoke_fake.yaml

# Real experiment (needs ANTHROPIC_API_KEY or an `ant auth login` profile):
.venv/bin/python -m cgrepair stream   --config configs/base1.yaml   # check acc_A curve + cost first
.venv/bin/python -m cgrepair mine     --config configs/base1.yaml   # see runs/base1_main/cases/mining_stats.json
.venv/bin/python -m cgrepair repair   --config configs/base1.yaml
.venv/bin/python -m cgrepair evaluate --config configs/base1.yaml
.venv/bin/python -m cgrepair report   --config configs/base1.yaml   # -> runs/base1_main/report/report.md
```

Every LLM call is cached in `runs/<tag>/llm_cache.sqlite`, so a crashed or repeated stage
never pays twice. Per-stage token use and cost are appended to `runs/<tag>/usage.json`.

### Using OpenAI instead

`configs/base1_openai.yaml` runs the same experiment on `gpt-5.4-mini` with reasoning
off, the backbone the released harness defaults to. Set `OPENAI_API_KEY`, optionally fill
in `llm.prices` so dollar costs show up in the report, and use that config in the
commands above. `provider: openai` works with any Chat Completions model name.

### Choosing the model (cost)

One model handles the agent, the curator and the repairs (`llm.model` in the config).
Nearly all the cost is input tokens from evaluation: every test re-sends the whole
cheatsheet, about 1.4k tokens. The full `base1.yaml` design (50 cases, 2 validation and
2 test items per fact, all of C) is about 95M input tokens. The budget design in
`base1_openai.yaml` (30 cases, smaller probe sets, `heldout_sample: 16`) is about 16M.
These are rough estimates, good to about ±50%:

| model | full design | budget design |
|---|---|---|
| `claude-opus-5-5` ($4 / $20 per M) | ~$400+ | ~$70 |
| `claude-sonnet-5-5` ($2 / $10) | ~$200 | ~$35 |
| `gpt-5.4-mini` ($0.75 / $4.50) | ~$70 | ~$15 |
| `claude-haiku-5-5` ($0.10 / $0.50) | ~$12 | ~$2 |

`llm.budget_usd` is a hard cap. Once a run has spent that much (tracked across restarts),
it refuses new API calls. Run `stream` first (~$3 on gpt-5.4-mini) and check
`usage.json` before continuing.

## Mapping to the proposal

| proposal | here |
|---|---|
| verify archived numbers, run demo | `make demo` runs; `results/verify_numbers.py` needs the `results/` folder (see Status) |
| one controlled environment (PropWorld) | Base-1, the same world as the released `configs/propworld_base1.yaml` |
| 30–50 confirmed regressions from a fixed stream with a real model | `mine.max_cases: 50`, confirmed with 2 extra samples |
| baselines (i)–(iv) + raw-episode retrieval | `no_repair`, `rollback`, `full_rewrite`, `local_patch`, `raw_episode` |
| Eq. (1), acceptance rule, report constituent accuracies | `repair.py`; the report shows Â_old / Â_recent separately |
| repair/validation disjoint from final evaluation | B (validation) and C (test) are disjoint from each other and from A |
| ablations: no counterexample, no locality | `local_patch_no_cex`, `local_patch_no_locality` |
| inference budgets tracked | calls / tokens / $ per case per method |
| error taxonomy | `eval/taxonomy.csv` (auto + manual column) |
| paired per-instance outcomes | paired W/T/L table, per-case JSONL |

## Design notes and limitations

- **Update granularity.** A transition M_{t-1}→M_t spans 6 curator updates (one
  checkpoint interval), matching the released eval cadence. Scoring after every single
  update would cost 6× more in evaluation.
- **Recent facts** are those gained on A in the transition. If a transition gained none,
  they fall back to facts taught in that window that are correct at t
  (`recent_kind` in each case).
- **Fair budgets.** Every LLM-based method gets up to K=3 candidates and the same
  validation probes. Both rewrite methods also see M_{t-1}, so they receive the same
  evidence as `local_patch`.
- **Taxonomy** labels are text heuristics over nonce tokens. Hand-check a sample before
  quoting them.
- **Scope.** Only single-fact worlds (`look`/`infer` ops) are supported; Base-2's
  multi-stage worlds would need a multi-fact case definition.
- Thinking models ignore the env's 96-token answer budget; the agent gets
  `llm.max_tokens.agent` (4000) with `effort: low`.

"""Offline tests: no network, no API key. Run: .venv/bin/python -m pytest tests -q"""

import json
from pathlib import Path

import yaml

from cgrepair.evaluate import label_regression
from cgrepair.memory import diff_clauses, edit_size, join_clauses, split_clauses
from cgrepair.repair import apply_patch, candidate_clauses

ROOT = Path(__file__).resolve().parents[1]

DC_V1 = """Version: 3
RULES AND PATTERNS
<memory_item>
<description>Env sita (Reference: Q1)</description>
<example>sita looks up shape: kel -> tul6, mux -> tul2</example>
</memory_item>
** Count: 4
<memory_item>
<description>Env jila</description>
<example>jila looks up color: be -> tul6</example>
</memory_item>
** Count: 2
GENERAL REASONING STRATEGIES
<memory_item>
<description>Always find the env token first</description>
<example>Then apply that env's lookup.</example>
</memory_item>
** Count: 9"""

# update: sita's clause loses the mux condition, counters churn, jila gains a fact
DC_V2 = DC_V1.replace("kel -> tul6, mux -> tul2", "kel -> tul6") \
    .replace("** Count: 4", "** Count: 5").replace("be -> tul6", "be -> tul6, em -> tul5") \
    .replace("** Count: 9", "** Count: 11")


def test_split_roundtrip_and_blocks():
    cl = split_clauses(DC_V1)
    assert join_clauses(cl) == DC_V1
    blocks = [c for c in cl if "<memory_item>" in c]
    assert len(blocks) == 3
    assert all(c.rstrip().split("\n")[-1].startswith("** Count") for c in blocks)


def test_diff_ignores_counters_and_finds_changed_clauses():
    oc, nc, changes = diff_clauses(DC_V1, DC_V2)
    changed_new = [nc[j] for ch in changes for j in range(*ch["new"])]
    assert len(changed_new) == 2
    assert any("sita" in c for c in changed_new) and any("jila" in c for c in changed_new)
    assert not any("Always find the env token" in c for c in changed_new)


def _case():
    return {"case_id": "t", "M_prev": DC_V1, "M_cur": DC_V2, "eid": "sita",
            "fact": "sita|shape=mux", "query": "env sita color=be shape=mux",
            "evidence": {"query": "env sita color=be shape=mux",
                         "old_action": "craft(tul2, obj)", "old_outcome": "success",
                         "new_action": "craft(tul6, obj)", "new_outcome": "no_effect"}}


def test_candidates_rank_counterexample_clause_first_and_patch_is_local():
    case = _case()
    cands = candidate_clauses(case, use_cex=True, k=3)
    assert "sita" in cands[0]["target"]
    patched = cands[0]["target"].replace("kel -> tul6", "kel -> tul6, mux -> tul2")
    new = apply_patch(case, cands[0], patched)
    nc_before, nc_after = split_clauses(DC_V2), split_clauses(new)
    diff = [i for i, (a, b) in enumerate(zip(nc_before, nc_after)) if a != b]
    assert len(nc_before) == len(nc_after) and len(diff) == 1
    assert "mux -> tul2" in new and "em -> tul5" in new      # recent gain kept


def test_edit_size():
    assert edit_size("a b c", "a b c")["changed_tokens"] == 0
    e = edit_size("a b c d", "a x c d")
    assert e["changed_tokens"] == 1 and abs(e["normalized"] - 0.25) < 1e-9


def test_taxonomy_labels():
    facts = {"sita|shape=mux": {"eid": "sita", "prop": "shape", "value": "mux", "tool": "tul2"},
             "jila|color=be": {"eid": "jila", "prop": "color", "value": "be", "tool": "tul6"}}
    base = {"fact": "sita|shape=mux", "M_prev": "E=sita: shape=mux -> tool=tul2"}
    assert label_regression({**base, "M_cur": "E=sita: shape=kel -> tool=tul6"}, facts) \
        == "lost_condition"
    assert label_regression({**base, "M_cur": "E=sita: shape=mux -> tool=tul5"}, facts) \
        == "faulty_procedure"
    assert label_regression({**base, "M_cur": "E=sita: shape=mux -> tool=tul2"}, facts) \
        == "retrieval_failure"
    assert label_regression({**base, "M_cur": "E=jila: shape=mux -> tool=tul2"}, facts) \
        == "misgrouping"


def test_pipeline_end_to_end_with_fake_llm(tmp_path, monkeypatch):
    """Full stream -> mine -> repair -> evaluate -> report on the real Base-1 world
    with the scripted fake model, shortened to 36 updates."""
    import cgrepair.cli as cli
    cfg = yaml.safe_load(open(ROOT / "configs" / "smoke_fake.yaml"))
    cfg["run"]["tag"] = "pytest_fake"
    cfg["stream"]["max_updates"] = 36
    cfg["mine"]["max_cases"] = 6
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    cli.main(["all", "--config", str(p)])
    run = tmp_path / "runs" / "pytest_fake"
    rows = [json.loads(l) for l in open(run / "eval" / "case_method_results.jsonl")]
    stats = json.load(open(run / "cases" / "mining_stats.json"))
    assert stats["cases_kept"] > 0
    by = {}
    for r in rows:
        by.setdefault(r["method"], []).append(r)
    assert set(by) == set(cfg["repair"]["methods"])
    mean = lambda m, k: sum(r[k] for r in by[m]) / len(by[m])
    assert mean("no_repair", "old_recovery") == 0.0      # by construction
    assert mean("rollback", "old_recovery") == 1.0
    assert mean("local_patch", "old_recovery") > 0.0
    assert (run / "report" / "report.md").exists()


def test_budget_cap_stops_new_calls(tmp_path):
    import pytest
    from cgrepair.llm import LLM, BudgetExceeded
    llm = LLM("fake", "fake", cache_path=tmp_path / "c.sqlite",
              prices={"fake": [1e6, 1e6]}, budget_usd=1.0)   # $1 per token
    llm.call("[Env: a]\nCurrent item: obj\n  x=y\nAvailable tools: t0", role="agent")
    assert llm.spent_usd >= 1.0
    with pytest.raises(BudgetExceeded):
        llm.call("a different prompt [Env: a]\nCurrent item: obj\n  x=y\nAvailable tools: t0",
                 role="agent")
    # cached calls stay free and allowed; spend survives a restart
    llm2 = LLM("fake", "fake", cache_path=tmp_path / "c.sqlite",
               prices={"fake": [1e6, 1e6]}, budget_usd=1.0)
    assert llm2.spent_usd == llm.spent_usd
    llm2.call("[Env: a]\nCurrent item: obj\n  x=y\nAvailable tools: t0", role="agent")

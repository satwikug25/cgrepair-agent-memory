"""python -m cgrepair <stage> --config configs/<name>.yaml

stages: stream | mine | repair | evaluate | report | all | cost
Outputs go to runs/<run.tag>/. Every LLM call is cached in runs/<tag>/llm_cache.sqlite,
so re-running a stage (or resuming after a crash) does not re-bill finished calls.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_cfg(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def make_llm(cfg: dict, run_dir: Path):
    from cgrepair.llm import LLM
    c = cfg["llm"]
    key = None
    if c.get("api_key_env"):
        key = os.environ.get(c["api_key_env"]) or None
    return LLM(provider=c["provider"], model=c["model"],
               cache_path=run_dir / "llm_cache.sqlite", effort=c.get("effort"),
               max_tokens=c.get("max_tokens"), prices=c.get("prices"), api_key=key,
               budget_usd=c.get("budget_usd"))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="cgrepair")
    ap.add_argument("stage", choices=["stream", "mine", "repair", "evaluate", "report",
                                      "all", "cost"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--methods", default=None, help="comma list; default from config")
    args = ap.parse_args(argv)

    cfg = load_cfg(args.config)
    run_dir = ROOT / "runs" / cfg["run"]["tag"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    if args.methods:
        cfg["repair"]["methods"] = args.methods.split(",")

    if args.stage == "report":
        from cgrepair.report import build_report
        print(build_report(run_dir, cfg))
        return

    from cgrepair.world import PropWorld
    world = PropWorld(cfg["env"], seed=cfg["run"].get("seed", 0))
    llm = make_llm(cfg, run_dir)
    stages = ["stream", "mine", "repair", "evaluate", "report"] if args.stage == "all" \
        else [args.stage]
    try:
        for st in stages:
            if st == "cost":
                print(json.dumps(llm.usage_snapshot(), indent=1))
            elif st == "stream":
                from cgrepair.stream import run_stream
                run_stream(cfg, world, llm, run_dir / "stream")
            elif st == "mine":
                from cgrepair.mine import mine_cases
                mine_cases(cfg, world, llm, run_dir)
            elif st == "repair":
                from cgrepair.mine import load_cases
                from cgrepair.repair import run_repairs
                run_repairs(cfg, world, llm, run_dir, load_cases(run_dir),
                            cfg["repair"]["methods"])
            elif st == "evaluate":
                from cgrepair.evaluate import evaluate_all
                from cgrepair.mine import load_cases
                from cgrepair.repair import load_repairs
                evaluate_all(cfg, world, llm, run_dir, load_cases(run_dir),
                             load_repairs(run_dir))
            elif st == "report":
                from cgrepair.report import build_report
                print(build_report(run_dir, cfg))
    finally:
        print(f"[cgrepair] total spent in this run so far: ${llm.spent_usd:.2f}"
              + (f" (cap ${llm.budget_usd:.2f})" if llm.budget_usd is not None else ""))
        usage_path = run_dir / "usage.json"
        prev = json.loads(usage_path.read_text()) if usage_path.exists() else []
        prev.append({"stage": args.stage, "usage": llm.usage_snapshot()})
        usage_path.write_text(json.dumps(prev, indent=1))

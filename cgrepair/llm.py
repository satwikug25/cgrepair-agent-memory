"""LLM access with a disk cache and per-tag cost accounting.

Every call goes through `LLM.call(prompt, role=..., sample=...)`:

* **Cache.** Responses are stored in SQLite keyed on (provider, model, effort,
  sample, prompt). Re-running a stage is free, and identical prompts are shared
  across repair methods (e.g. evaluating the same memory on the same item).
  `sample` is part of the key so the regression-confirmation step can ask for an
  independent second/third answer to the same prompt.
* **Accounting.** Each response's token usage and dollar cost are stored with it.
  Usage is attributed to the active *tag* (set with `with llm.tag("local_patch"):`)
  and role. Both "live" (actually billed in this process) and "nominal" (what the
  call cost when first made, counting cache hits) are tracked, so the inference
  budget of a method is reported the same whether or not its calls were cached.

Providers:
  anthropic  the official `anthropic` SDK, `client.messages.create`.
  openai     the `openai` SDK, Chat Completions (same parameter shape as the
             released harness's bench/backends/openai.py).
  fake       a deterministic offline stand-in (cgrepair.fake_llm) used by tests
             and the dry run; it never touches the network.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Optional

# $ per 1M tokens (input, output). Source: claude-api skill model table,
# cached 2026-11-03. Override in config with `llm.prices`.
DEFAULT_PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1.00, 5.00),
    "fake": (0.0, 0.0),
}


class BudgetExceeded(RuntimeError):
    pass


class LLM:
    def __init__(self, provider: str = "anthropic", model: str = "claude-opus-5-5",
                 *, cache_path: Path, effort: Optional[Dict[str, str]] = None,
                 max_tokens: Optional[Dict[str, int]] = None,
                 prices: Optional[Dict[str, Any]] = None,
                 api_key: Optional[str] = None, max_retries: int = 6,
                 budget_usd: Optional[float] = None):
        self.provider = provider
        self.model = model
        # effort per role; None = model default
        self.effort = dict(effort or {})
        # API max_tokens per role. Thinking models spend tokens before the
        # visible answer, so the env's tiny answer budget (96) is NOT passed
        # through; this floor is used instead.
        self.max_tokens = {"agent": 4000, "curator": 16000, "repair": 16000,
                           **(max_tokens or {})}
        p = {**DEFAULT_PRICES, **{k: tuple(v) for k, v in (prices or {}).items()}}
        if model not in p and provider != "fake":
            import sys
            print(f"[llm] WARNING: no price for {model!r}; token counts are still "
                  f"recorded but $ cost will read 0. Set llm.prices in the config.",
                  file=sys.stderr)
        self.price_in, self.price_out = p.get(model, (0.0, 0.0))
        self.budget_usd = budget_usd
        if budget_usd is not None and provider != "fake" and model not in p:
            raise ValueError(
                f"llm.budget_usd is set but there is no price for {model!r}, so "
                f"spending cannot be tracked. Add llm.prices: {{{model}: [in, out]}}.")
        self._api_key = api_key
        self._max_retries = max_retries
        self._client = None
        self._fake = None
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(cache_path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT)")
        self._db.commit()
        # Money already spent in this run directory: every billed call is stored
        # in the cache together with its cost, so this survives restarts.
        self.spent_usd = sum(json.loads(v).get("cost_usd", 0.0)
                             for (v,) in self._db.execute("SELECT v FROM cache"))
        self._lock = threading.Lock()
        # One repair method runs at a time, but its evaluations fan out over
        # worker threads, so the tag is process-wide rather than thread-local.
        self._tagname = "untagged"
        # usage[tag][role] -> counters
        self.usage: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(float)))

    # ------------------------------------------------------------ tagging -- #
    @contextlib.contextmanager
    def tag(self, name: str):
        prev = self._tagname
        self._tagname = name
        try:
            yield
        finally:
            self._tagname = prev

    def current_tag(self) -> str:
        return self._tagname

    # -------------------------------------------------------------- calls -- #
    def _key(self, prompt: str, role: str, sample: int) -> str:
        h = hashlib.sha256()
        for part in (self.provider, self.model, str(self.effort.get(role)),
                     str(self.max_tokens.get(role)), str(sample), prompt):
            h.update(part.encode("utf-8"))
            h.update(b"\x00")
        return h.hexdigest()

    def call(self, prompt: str, *, role: str, sample: int = 0) -> str:
        key = self._key(prompt, role, sample)
        with self._lock:
            row = self._db.execute("SELECT v FROM cache WHERE k=?", (key,)).fetchone()
        if row is not None:
            rec = json.loads(row[0])
            self._account(role, rec, live=False)
            return rec["text"]
        if self.budget_usd is not None and self.spent_usd >= self.budget_usd:
            raise BudgetExceeded(
                f"spending cap reached: ${self.spent_usd:.2f} of "
                f"llm.budget_usd=${self.budget_usd:.2f} already spent in this run. "
                f"Finished calls are cached; raise the cap to continue.")
        rec = self._generate(prompt, role, sample)
        with self._lock:
            self.spent_usd += rec.get("cost_usd", 0.0)
            self._db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)",
                             (key, json.dumps(rec)))
            self._db.commit()
        self._account(role, rec, live=True)
        return rec["text"]

    def fn(self, role: str, sample: int = 0) -> Callable[..., str]:
        """A `(prompt, max_tokens) -> str` callable for the bench/agentmem code,
        which passes its own small max_tokens; we ignore it (see __init__)."""
        def _f(prompt: str, max_tokens: int = 0) -> str:
            return self.call(prompt, role=role, sample=sample)
        return _f

    def _account(self, role: str, rec: Dict[str, Any], *, live: bool) -> None:
        u = self.usage[self.current_tag()][role]
        with self._lock:
            u["calls"] += 1
            u["input_tokens"] += rec.get("input_tokens", 0)
            u["output_tokens"] += rec.get("output_tokens", 0)
            u["cost_usd"] += rec.get("cost_usd", 0.0)
            if live:
                u["live_calls"] += 1
                u["live_cost_usd"] += rec.get("cost_usd", 0.0)

    def usage_snapshot(self) -> Dict[str, Any]:
        return json.loads(json.dumps(self.usage))

    # ---------------------------------------------------------- providers -- #
    def _generate(self, prompt: str, role: str, sample: int) -> Dict[str, Any]:
        if self.provider == "fake":
            if self._fake is None:
                from cgrepair.fake_llm import FakeLLM
                self._fake = FakeLLM()
            text = self._fake(prompt, role=role, sample=sample)
            tin, tout = len(prompt.split()), len(text.split())
            return {"text": text, "input_tokens": tin, "output_tokens": tout,
                    "cost_usd": tin / 1e6 * self.price_in + tout / 1e6 * self.price_out}
        if self.provider == "anthropic":
            return self._anthropic(prompt, role)
        if self.provider == "openai":
            return self._openai(prompt, role)
        raise ValueError(f"unknown llm provider {self.provider!r}")

    def _openai(self, prompt: str, role: str) -> Dict[str, Any]:
        """Chat Completions, in the same parameter shape as the released harness
        (bench/backends/openai.py): reasoning models (gpt-5*, o*) take
        max_completion_tokens + reasoning_effort; others max_tokens + temperature 0."""
        import openai

        if self._client is None:
            kw = {"max_retries": self._max_retries}
            if self._api_key:
                kw["api_key"] = self._api_key
            self._client = openai.OpenAI(**kw)
        m = self.model.lower()
        params: Dict[str, Any] = {"model": self.model,
                                  "messages": [{"role": "user", "content": prompt}]}
        if m.startswith(("gpt-5", "o1", "o3", "o4")):
            params["max_completion_tokens"] = int(self.max_tokens.get(role, 4000))
            if self.effort.get(role):
                params["reasoning_effort"] = self.effort[role]
        else:
            params["max_tokens"] = int(self.max_tokens.get(role, 4000))
            params["temperature"] = 0.0
        last: Optional[Exception] = None
        for attempt in range(4):
            try:
                resp = self._client.chat.completions.create(**params)
                break
            except (openai.RateLimitError, openai.APIConnectionError,
                    openai.InternalServerError) as exc:
                last = exc
                time.sleep(min(60, 5 * 2 ** attempt))
        else:
            raise RuntimeError(f"openai call failed after retries: {last}") from last
        choice = resp.choices[0]
        text = (choice.message.content or "").strip()
        tin = int(getattr(resp.usage, "prompt_tokens", 0) or 0)
        tout = int(getattr(resp.usage, "completion_tokens", 0) or 0)
        cost = tin / 1e6 * self.price_in + tout / 1e6 * self.price_out
        return {"text": text, "input_tokens": tin, "output_tokens": tout,
                "cost_usd": cost, "stop_reason": choice.finish_reason}

    def _anthropic(self, prompt: str, role: str) -> Dict[str, Any]:
        import anthropic

        if self._client is None:
            kw = {"max_retries": self._max_retries}
            if self._api_key:
                kw["api_key"] = self._api_key
            self._client = anthropic.Anthropic(**kw)
        params: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": int(self.max_tokens.get(role, 4000)),
            "messages": [{"role": "user", "content": prompt}],
        }
        if self.effort.get(role):
            params["output_config"] = {"effort": self.effort[role]}
        last: Optional[Exception] = None
        for attempt in range(4):
            try:
                resp = self._client.messages.create(**params)
                break
            except (anthropic.RateLimitError, anthropic.APIConnectionError,
                    anthropic.InternalServerError) as exc:
                # SDK already retried max_retries times; back off further.
                last = exc
                time.sleep(min(60, 5 * 2 ** attempt))
        else:
            raise RuntimeError(f"anthropic call failed after retries: {last}") from last
        text = "".join(b.text for b in resp.content if b.type == "text")
        if resp.stop_reason == "refusal":
            text = ""
        u = resp.usage
        tin = (u.input_tokens or 0) + (getattr(u, "cache_read_input_tokens", 0) or 0) \
            + (getattr(u, "cache_creation_input_tokens", 0) or 0)
        tout = u.output_tokens or 0
        cost = tin / 1e6 * self.price_in + tout / 1e6 * self.price_out
        return {"text": text, "input_tokens": tin, "output_tokens": tout,
                "cost_usd": cost, "stop_reason": resp.stop_reason}

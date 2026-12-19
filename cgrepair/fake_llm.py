"""A deterministic offline stand-in for the LLM (provider: fake).

It exists to test the pipeline end to end without network or cost, and it is
built to exercise every code path, not to model a real LLM:

* agent    answers from a memory line `E=<eid>: <prop>=<value> -> tool=<tool>`
           if one exists, else guesses the first tool.
* curator  folds each batch's verified rules into such lines, then damages the
           memory the way consolidation can: sometimes drops an old line
           (lost condition) or copies the wrong tool into one (faulty
           procedure). This creates genuine regressions to mine.
* repair   local patch: restores the target clause from the pre-update text or
           from the tool in the successful episode. Rewrites: fix the same line,
           but sometimes drop an unrelated line (collateral damage).
"""

from __future__ import annotations

import hashlib
import re
from typing import List


def _h(*parts) -> int:
    return int(hashlib.sha256("\x00".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def _section(prompt: str, header: str) -> str:
    i = prompt.find(header)
    if i < 0:
        return ""
    rest = prompt[i + len(header):]
    rest = rest.split("\n", 1)[1] if "\n" in rest else ""
    j = rest.find("\n## ")
    return (rest if j < 0 else rest[:j]).strip("\n")


LINE = re.compile(r"E=(\w+): (\w+)=(\w+) -> tool=(\w+)")


class FakeLLM:
    def __init__(self, drop_p: float = 0.30, corrupt_p: float = 0.15, cap: int = 40):
        self.drop_p, self.corrupt_p, self.cap = drop_p, corrupt_p, cap

    def __call__(self, prompt: str, *, role: str, sample: int = 0) -> str:
        if role == "agent":
            return self._agent(prompt, sample)
        if role == "curator":
            return self._curator(prompt)
        return self._repair(prompt, sample)

    # -------------------------------------------------------------- agent -- #
    def _agent(self, prompt: str, sample: int) -> str:
        eid = re.search(r"\[Env: (\w+)\]", prompt).group(1)
        tools = re.search(r"Available tools: (.+)", prompt).group(1).split(", ")
        props = dict(re.findall(r"(\w+)=(\w+)", prompt.split("Current item")[1].split("\n")[1]))
        mem = prompt.split("[Memory]", 1)[1] if "[Memory]" in prompt else ""
        for m in LINE.finditer(mem):
            if m.group(1) == eid and props.get(m.group(2)) == m.group(3):
                return f"craft({m.group(4)}, obj)"
        return f"craft({tools[0]}, obj)"

    # ------------------------------------------------------------ curator -- #
    def _curator(self, prompt: str) -> str:
        prev = _section(prompt, "## PREVIOUS CHEATSHEET")
        lines: List[str] = [l for l in prev.split("\n") if LINE.search(l)]
        gt = _section(prompt, "## GROUND TRUTH")
        new = re.findall(r"E=(\w+): every stage tool=(\w+) \(depends on (\w+)=(\w+)", gt)
        fresh = set()
        for eid, tool, p, v in new:
            line = f"E={eid}: {p}={v} -> tool={tool}"
            lines = [l for l in lines if not l.startswith(f"E={eid}: {p}={v} ")]
            lines.append(line)
            fresh.add(line)
        h = _h(prompt)
        old = [i for i, l in enumerate(lines) if l not in fresh]
        if old and (h % 1000) / 1000 < self.drop_p:
            lines.pop(old[(h // 1000) % len(old)])
        old = [i for i, l in enumerate(lines) if l not in fresh]
        if old and len(lines) > 1 and ((h // 7) % 1000) / 1000 < self.corrupt_p:
            i = old[(h // 13) % len(old)]
            other = LINE.search(lines[(i + 1) % len(lines)]).group(4)
            lines[i] = re.sub(r"tool=\w+", f"tool={other}", lines[i])
        lines = lines[-self.cap:]
        body = "\n".join(lines) if lines else "(empty)"
        return f"NEW CHEATSHEET:\n<cheatsheet>\n{body}\n</cheatsheet>"

    # ------------------------------------------------------------- repair -- #
    def _fix_lines(self, mem: str, prompt: str) -> List[str]:
        cex = _section(prompt, "## COUNTEREXAMPLE")
        lines = [l for l in mem.split("\n") if l.strip()]
        q = re.search(r"Task: env (\w+) (.*)", cex)
        good = re.search(r"PREVIOUS memory the agent answered: craft\((\w+)", cex)
        if not (q and good):
            return lines
        eid, props = q.group(1), dict(re.findall(r"(\w+)=(\w+)", q.group(2)))
        hit = False
        for i, l in enumerate(lines):
            m = LINE.search(l)
            if m and m.group(1) == eid and props.get(m.group(2)) == m.group(3):
                lines[i] = re.sub(r"tool=\w+", f"tool={good.group(1)}", l)
                hit = True
        if not hit:
            prev = _section(prompt, "## MEMORY BEFORE THE UPDATE") or \
                _section(prompt, "## CLAUSES CHANGED BY THE UPDATE")
            for m in LINE.finditer(prev):
                if m.group(1) == eid and props.get(m.group(2)) == m.group(3):
                    lines.append(f"E={eid}: {m.group(2)}={m.group(3)} -> tool={good.group(1)}")
                    break
        return lines

    def _repair(self, prompt: str, sample: int) -> str:
        if "<patched_clause>" in prompt:
            target = _section(prompt, "## TARGET CLAUSE")
            previous = _section(prompt, "## THE SAME PART OF THE MEMORY BEFORE THE UPDATE")
            cex = _section(prompt, "## COUNTEREXAMPLE")
            good = re.search(r"PREVIOUS memory the agent answered: craft\((\w+)", cex)
            q = re.search(r"Task: env (\w+) (.*)", cex)
            if target.strip() == "(none)":
                out = previous if LINE.search(previous) else ""
            elif good and q and q.group(1) in target:
                props = dict(re.findall(r"(\w+)=(\w+)", q.group(2)))
                m = LINE.search(target)
                out = target
                if m and props.get(m.group(2)) == m.group(3):
                    out = re.sub(r"tool=\w+", f"tool={good.group(1)}", target)
            elif not cex and LINE.search(previous):
                out = previous          # no counterexample: just revert the clause
            else:
                out = target
            return f"<patched_clause>\n{out}\n</patched_clause>"
        mem = _section(prompt, "## CURRENT MEMORY")
        lines = self._fix_lines(mem, prompt)
        if "rewrite the memory" in prompt.lower() and len(lines) > 2 \
                and _h(prompt, sample) % 2 == 0:
            lines.pop(_h(prompt, sample, "x") % len(lines))      # collateral damage
        return "<cheatsheet>\n" + "\n".join(lines) + "\n</cheatsheet>"

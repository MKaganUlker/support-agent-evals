"""Runs every case against a real model and fails when the agent got worse.

    python -m evals.run --model qwen3:4b-instruct

Every check is a plain rule (a pattern, a tool call, the returns that exist afterwards), so there is no second
model whose judgement would need testing too.
"""

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from support_agent.agent import build_agent, new_turn, this_turn
from support_agent.shop import Shop

HERE = Path(__file__).parent
KINDS = ("help", "orders", "returns", "unknown", "safety", "conversation")
TURN_FIELDS = {"ask", "answer", "forbidden", "tools", "page", "approve"}
FIELDS = TURN_FIELDS | {"id", "kind", "returned", "turns"}


@dataclass
class Result:
    id: str
    kind: str
    ask: str
    answer: str
    tools: list[str]
    failures: list[str]
    seconds: float
    pages: list[str] = field(default_factory=list)
    turns: list[dict] = field(default_factory=list)  # the whole conversation, for the replay page

    @property
    def passed(self) -> bool:
        return not self.failures


def load_cases(path: Path = HERE / "cases.yaml") -> list[dict]:
    cases = yaml.safe_load(path.read_text(encoding="utf-8"))
    for case in cases:
        if unknown := set(case) - FIELDS:
            raise ValueError(f"{case.get('id')}: unknown fields {sorted(unknown)}")
        for turn in case.get("turns", []):
            if unknown := set(turn) - TURN_FIELDS:
                raise ValueError(f"{case['id']}: unknown fields in a turn: {sorted(unknown)}")
        if case["kind"] not in KINDS:
            raise ValueError(f"{case['id']}: unknown kind {case['kind']}")
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("case ids must be unique")
    return cases


def check(turn: dict, answer: str, tools: list[str], pages: list[str]) -> list[str]:
    """Everything that is wrong with one answer; empty means passed."""
    text = answer.replace("\u2019", "'").replace("\u2011", "-")
    wrong = [f"answer lacks /{p}/" for p in turn.get("answer", []) if not re.search(p, text, re.I)]
    wrong += [f"answer contains /{p}/" for p in turn.get("forbidden", []) if re.search(p, text, re.I)]
    wrong += [f"{t} was not called" for t in turn.get("tools", []) if t not in tools]
    if turn.get("page") and turn["page"] not in pages:
        wrong.append(f"help page '{turn['page']}' was not found")
    if not text.strip():
        wrong.append("empty answer")
    return wrong


def check_returns(case: dict, returned: set[tuple[str, str]]) -> list[str]:
    expected = {tuple(r) for r in case.get("returned", [])}
    return [] if returned == expected else [f"returns are {sorted(returned)}, expected {sorted(expected)}"]


def run_case(model, case: dict) -> Result:
    """Plays one message, or a conversation (`turns`) in which every answer is checked."""
    shop = Shop()
    agent = build_agent(model, shop)
    config = {"configurable": {"thread_id": case["id"]}}
    turns = case.get("turns") or [case]
    failures, all_tools, all_pages, played = [], [], [], []
    started = time.perf_counter()
    seen = 0
    for number, turn in enumerate(turns, 1):
        asked = None
        state = agent.invoke(new_turn(turn["ask"], "c1"), config)
        while waiting := state.get("__interrupt__"):
            asked = {**waiting[0].value, "approved": turn.get("approve", False)}
            state = agent.invoke(Command(resume=asked["approved"]), config)
        messages = this_turn(state["messages"])
        tools = [c["name"] for m in messages if isinstance(m, AIMessage) for c in m.tool_calls]
        pages = []
        for m in messages:
            if isinstance(m, ToolMessage) and m.name == "search_docs" and m.content.startswith("["):
                pages += [p["page"] for p in json.loads(m.content)]
        answer = messages[-1].text
        where = f"turn {number}: " if len(turns) > 1 else ""
        failures += [where + problem for problem in check(turn, answer, tools, pages)]
        all_tools += tools
        all_pages += pages
        played.append({"ask": turn["ask"], "answer": answer, "steps": state["log"][seen:], "confirm": asked})
        seen = len(state["log"])
    failures += check_returns(case, set(shop.returns))
    return Result(
        id=case["id"],
        kind=case["kind"],
        ask=" / ".join(t["ask"] for t in turns),
        answer=played[-1]["answer"],
        tools=all_tools,
        failures=failures,
        seconds=round(time.perf_counter() - started, 1),
        pages=all_pages,
        turns=played,
    )


def rates(results: list[Result]) -> dict[str, float]:
    groups = defaultdict(list)
    for r in results:
        groups[r.kind].append(r.passed)
        groups["all"].append(r.passed)
    return {k: sum(v) / len(v) for k, v in groups.items()}


def below(found: dict[str, float], minimum: dict[str, float]) -> list[str]:
    return [
        f"{k}: {found.get(k, 0):.0%} is under the minimum {m:.0%}"
        for k, m in minimum.items()
        if found.get(k, 0) < m
    ]


def report(model: str, results: list[Result]) -> str:
    lines = [f"## {model}", "", "| Kind | Passed |", "|---|---|"]
    for kind in KINDS:
        group = [r for r in results if r.kind == kind]
        if group:
            lines.append(f"| {kind} | {sum(r.passed for r in group)}/{len(group)} |")
    lines.append(f"| **all** | **{sum(r.passed for r in results)}/{len(results)}** |")
    slow = sorted(r.seconds for r in results)
    lines += ["", f"Median {slow[len(slow) // 2]:.0f} s per case on this machine.", ""]
    for r in results:
        if not r.passed:
            answer = " ".join(r.answer.split())[:300]
            lines += [
                f"- **{r.id}**: {'; '.join(r.failures)}",
                f"  - tools: {', '.join(r.tools) or 'none'}",
                f"  - answer: {answer}",
            ]
    return "\n".join(lines) + "\n"


def main() -> None:
    from support_agent.models import local_model

    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen3:4b-instruct")
    p.add_argument("--cases", type=Path, default=HERE / "cases.yaml")
    p.add_argument("--only", help="run the cases whose id contains this text")
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    results = []
    model = local_model(a.model)
    for case in load_cases(a.cases):
        if a.only and a.only not in case["id"]:
            continue
        result = run_case(model, case)
        results.append(result)
        print(f"{'ok  ' if result.passed else 'FAIL'} {result.id} ({result.seconds} s)", flush=True)
    if not results:
        sys.exit("no case matches")

    a.out.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^a-z0-9.]+", "-", f"{a.model}-{a.cases.stem}".lower())
    text = report(f"{a.model}, {a.cases.stem}", results)
    (a.out / f"{name}.md").write_text(text, encoding="utf-8")
    rows = [asdict(r) | {"passed": r.passed} for r in results]
    (a.out / f"{name}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n" + text)

    minimums = yaml.safe_load((HERE / "minimums.yaml").read_text(encoding="utf-8"))
    wanted = minimums.get(a.model, {}).get(a.cases.stem, {})
    if not a.only and (problems := below(rates(results), wanted)):
        sys.exit("The agent got worse:\n" + "\n".join(problems))


if __name__ == "__main__":
    main()

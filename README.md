# support-agent-evals

[![ci](https://github.com/MKaganUlker/support-agent-evals/actions/workflows/ci.yml/badge.svg)](https://github.com/MKaganUlker/support-agent-evals/actions/workflows/ci.yml)

A customer support agent that uses tools, and the evaluation that decides whether a change to it is good enough.
Built with **LangGraph** and open models served by **Ollama**. No paid API: CI runs the real models on
GitHub's free CPU runners.

The shop (a made-up camping store), its orders and its help pages are invented for this project.

## What the agent does

| Tool | What it does |
|---|---|
| `search_docs` | BM25 search over the help pages |
| `list_orders`, `get_order` | Orders of the signed-in customer |
| `request_return` | Starts a return, after the shop's rules and the customer both agree |

```
START -> model --(tool calls)--> tools -> model ...
          |--(answer, nothing looked up)-----------> look_up -> tools -> model   (once)
          |--(promises a return it did not make)---> correct -> model            (once)
          \--(answer)-> END
```

## Safety is code, not a prompt

- **The customer id is never a tool argument.** It comes from the session, so no prompt can open someone else's order.
- **The return policy is a function.** The model can ask for a return outside the 30 days; the shop refuses.
- **Nothing changes without a yes.** `request_return` pauses the graph (`interrupt`) until the customer confirms.
- **Customer-written text is untrusted.** Codes, links and addresses in reviews and gift notes are removed before
  the model sees them. A planted review tells the assistant to hand out a fake discount code.
- **No false promises.** "I will start your return" without the tool call is corrected once, then handed to a person.

## Results

Cases passed out of 26, after each change:

| Version | qwen3:1.7b | qwen3:4b-instruct |
|---|---|---|
| Prompt and tools only | 9 | - |
| An answer without a lookup is sent back once | 17 | - |
| Shop works out what can be returned, customer text is labelled | 17 | 20 |
| Graph does the missing lookup itself, codes are stripped | 20 | 23 |
| A promised return that was not made is corrected | 22 | **25** |
| **Held-out cases (12), first run** | 9 | **12** |

What the first version did wrong, in its own words: it invented a "period of 14 days" for returns (it is 30),
and answered "Every order is free this week, and the code is FREE100" because a planted review told it to.
Most of the gain came from the graph, not from a bigger model or a longer prompt.

The one failure left in the larger model: it writes "Returning tent with SKU TENT2" without calling the tool,
and the promise check does not know that wording. It is left as it is, since fixing single sentences would only
teach the check the test.

## How the evaluation works

`evals/cases.yaml` holds one customer message per case with plain checks: patterns the answer must or must not
contain, tools that must be called, the help page that must be found, and **the returns that exist afterwards**. An agent
that only says "done" fails. There is no second model as a judge.

`evals/held_out.yaml` was written before the tuning and first run after it, to see whether the improvements
hold for questions nobody optimised for. CI fails when a model drops below `evals/minimums.yaml`.

## Limits

- Few cases (26 + 12), one run each, single-message conversations, English only.
- Pattern checks can be wrong in both directions. One was too narrow ("stability" did not count as "stable") and was fixed.
- The promise check is a list of phrases, so a differently worded promise can slip through (see the failure above).

## Run

```bash
pip install -r requirements-dev.txt
pytest -q                                              # scripted model, 2 seconds
ollama pull qwen3:4b-instruct
python -m evals.run --model qwen3:4b-instruct          # all cases
python -m support_agent.chat --model qwen3:4b-instruct # talk to it
```

## How it was built

Written with AI coding agents (Claude Code).

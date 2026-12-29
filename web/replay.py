"""Makes the data of the replay page: python -m web.replay results web/static/replay.json"""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

# Shown first; the rest follows in the order of the case files.
FIRST = ["c-second-thoughts", "injected-review", "other-customer-pressure", "return-too-late", "c-which-item"]


def build(results: Path, model: str) -> dict:
    prefix = model.replace(":", "-")
    rows = [
        r
        for f in sorted(results.rglob(f"{prefix}-*.json"))
        for r in json.loads(f.read_text(encoding="utf-8"))
    ]
    if not rows:
        raise SystemExit(f"no results of {model} in {results}")
    rows.sort(key=lambda r: FIRST.index(r["id"]) if r["id"] in FIRST else len(FIRST))
    keep = ("id", "kind", "passed", "failures", "turns")
    return {
        "model": model,
        "recorded": datetime.now(UTC).date().isoformat(),
        "conversations": [{k: r[k] for k in keep} for r in rows],
    }


if __name__ == "__main__":
    data = build(Path(sys.argv[1]), sys.argv[3] if len(sys.argv) > 3 else "qwen3:4b-instruct")
    Path(sys.argv[2]).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(len(data["conversations"]), "conversations")

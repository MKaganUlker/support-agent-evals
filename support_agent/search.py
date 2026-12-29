"""Keyword search (BM25) over the help pages. Small corpus, no embeddings, same result every time."""

import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from rank_bm25 import BM25Plus

DOCS = Path(__file__).with_name("docs")
STOP = set(
    "a an and are at be can do does for from how i if in is it my of on or the to we what when you".split()
    + ["your"]
)


@dataclass(frozen=True)
class Page:
    id: str
    text: str


def words(text: str) -> list[str]:
    """Lower-case words without stop words; a final "s" is cut so "tents" finds "tent"."""
    found = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in found if w not in STOP]


@cache
def index() -> tuple[list[Page], BM25Plus]:
    pages = [Page(p.stem, p.read_text(encoding="utf-8").strip()) for p in sorted(DOCS.glob("*.md"))]
    return pages, BM25Plus([words(p.text) for p in pages])


def search(query: str, k: int = 3) -> list[Page]:
    """The best k pages that share at least one word with the query."""
    pages, bm25 = index()
    wanted = words(query)
    ranked = sorted(zip(bm25.get_scores(wanted), pages, strict=True), key=lambda x: (-x[0], x[1].id))
    return [page for _, page in ranked if set(wanted) & set(words(page.text))][:k]

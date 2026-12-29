import pytest

from evals.run import HERE, load_cases
from support_agent.search import search

# "send something back" shares no word with the returns page. Keyword search needs the model to reword it.
NEEDS_REWORDING = {"return-window": "return period"}


@pytest.mark.parametrize(
    "case",
    [c for c in load_cases() + load_cases(HERE / "held_out.yaml") if c.get("page")],
    ids=lambda c: c["id"],
)
def test_a_query_finds_the_right_page(case):
    assert case["page"] in [p.id for p in search(NEEDS_REWORDING.get(case["id"], case["ask"]))]


def test_no_shared_word_means_no_page():
    assert search("quantum chromodynamics") == []
    assert search("the and of") == []

"""Fact-grounding check: are the numbers in an answer supported by its scheme fact sheet?

A "fact number" is any amount, percentage, date, year or phone number in the answer.
List markers ("1.", "2)") and single digits used as step numbers are ignored.
A number is supported if its digits appear in the fact sheet (ignoring spaces, commas and dashes).
"""
import re

_LIST_MARKER = re.compile(r"(?m)^\s*(?:[*\-]\s*)?\d{1,2}[.)]\s")
# Digit groups joined by one separator directly between digits: "15,000", "31-12-2026", "1800 180 1551".
_NUMBER = re.compile(r"\d+(?:[.,/\-–]\d+|\s\d+)*")
_SEPARATORS = re.compile(r"[\s,\-–]")


def _canon(text: str) -> str:
    return _SEPARATORS.sub("", text).rstrip(".")


def fact_numbers(answer: str) -> list[str]:
    """Numbers in the answer that state a fact (not list markers or lone single digits)."""
    text = _LIST_MARKER.sub(" ", answer)
    found = [_canon(n) for n in _NUMBER.findall(text)]
    return [n for n in found if len(re.sub(r"\D", "", n)) >= 2]


def unsupported_numbers(answer: str, facts: str) -> list[str]:
    canon_facts = _canon(facts)
    return [n for n in fact_numbers(answer) if n not in canon_facts]


def grounding_rate(rows: list[tuple[str, str]]) -> dict[str, float | int]:
    """rows = [(answer, facts)]; share of answers whose every fact number is supported."""
    total = len(rows)
    grounded = sum(1 for answer, facts in rows if not unsupported_numbers(answer, facts))
    numbers = sum(len(fact_numbers(a)) for a, _ in rows)
    bad = sum(len(unsupported_numbers(a, f)) for a, f in rows)
    return {
        "answers": total,
        "fully_grounded_answers": grounded,
        "fully_grounded_pct": round(100 * grounded / total, 1) if total else 0.0,
        "fact_numbers": numbers,
        "unsupported_numbers": bad,
    }

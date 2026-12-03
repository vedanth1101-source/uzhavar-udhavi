import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grounding import fact_numbers, grounding_rate, unsupported_numbers  # noqa: E402

FACTS = "Rs 6,000 per year in three installments of Rs 2,000. Helpline: 155261. Kisan Call Centre: 1800-180-1551. Released 30 Oct 2026."


def test_ignores_list_markers_and_single_digits() -> None:
    answer = "1. பதிவு செய்யவும்\n2) eKYC முடிக்கவும்\n* 3. 3 தவணைகள்"
    assert fact_numbers(answer) == []


def test_supported_numbers_match_despite_formatting() -> None:
    answer = "ஆண்டுக்கு ரூ. 6000, 1800 180 1551 அழைக்கவும், 155261"
    assert unsupported_numbers(answer, FACTS) == []


def test_flags_invented_amounts_dates_and_phones() -> None:
    answer = "ரூ. 15,000 மானியம், கடைசி தேதி 31-12-2026, போன் 0452-2483903"
    assert unsupported_numbers(answer, FACTS) == ["15000", "31122026", "04522483903"]


def test_grounding_rate_counts_fully_grounded_answers() -> None:
    rows = [("ரூ. 6,000 கிடைக்கும்", FACTS), ("ரூ. 9,999 கிடைக்கும்", FACTS)]
    assert grounding_rate(rows) == {
        "answers": 2,
        "fully_grounded_answers": 1,
        "fully_grounded_pct": 50.0,
        "fact_numbers": 2,
        "unsupported_numbers": 1,
    }

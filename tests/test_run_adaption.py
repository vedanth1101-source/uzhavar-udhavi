import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from run_adaption import (  # noqa: E402
    _parse_questions,
    dedupe_questions,
    retag,
    stratified_sample,
    upload_frame,
    validate_question,
)


def test_retag_prefers_question_over_off_topic_answer() -> None:
    df = pd.DataFrame(
        [
            {
                "query_en": "Asking about crop insurance for banana",
                "query_ta": "",
                "completion": "Recommended for Pradhan Mantri Kisan Maan-dhan Yojana pension",
                "scheme": "pm_kisan_maandhan",
                "context": "old",
            },
            {
                "query_en": "asking about govt schemes",
                "query_ta": "",
                "completion": "PM Kisan samman nidhi details",
                "scheme": "other_scheme",
                "context": "old",
            },
        ]
    )
    out = retag(df)
    assert list(out["scheme"]) == ["crop_insurance", "pm_kisan"]
    assert out["context"].str.startswith("SCHEME").all()


def test_dedupe_questions_removes_holdout_leaks_and_duplicates() -> None:
    seed = pd.DataFrame(
        {
            "id": ["1", "2", "3", "4"],
            "question_ta": ["பணம் வரல?", "பணம் வரல ?", "காப்பீடு எப்படி?", "கடன் அட்டை?"],
            "completion": ["short", "a much longer answer", "x", "y"],
        }
    )
    holdout = pd.DataFrame({"question_ta": ["கடன் அட்டை?"]})
    out = dedupe_questions(seed, holdout)
    assert list(out["id"]) == ["2", "3"]  # "4" leaks into hold-out; "1" duplicates "2" with a shorter answer


def test_parse_questions_extracts_array_inside_prose() -> None:
    text = 'Here you go:\n[{"id": "a", "question": "என் PM-KISAN பணம் ஏன் வரவில்லை?"}, {"id": "b", "question": "பயிர் காப்பீடு எப்படி?"}]'
    assert _parse_questions(text, ["a", "b"]) == {
        "a": "என் PM-KISAN பணம் ஏன் வரவில்லை?",
        "b": "பயிர் காப்பீடு எப்படி?",
    }


def test_parse_questions_rejects_missing_ids() -> None:
    with pytest.raises(ValueError, match="missing ids"):
        _parse_questions('[{"id": "a", "question": "கேள்வி"}]', ["a", "b"])


def test_parse_questions_rejects_non_json() -> None:
    with pytest.raises(ValueError, match="No JSON array"):
        _parse_questions("sorry, I cannot help", ["a"])


@pytest.mark.parametrize(
    "question, problem",
    [
        ("Why is my PM-KISAN money not credited?", "no Tamil script"),
        ("ஏன்?", "length 4"),
        ("என் எண் 9442522869, பணம் வரவில்லை ஏன்?", "contains PII"),
    ],
)
def test_validate_question_flags_problems(question: str, problem: str) -> None:
    assert validate_question(question) == problem


def test_validate_question_accepts_good_tamil_question() -> None:
    assert validate_question("எனக்கு PM-KISAN 24வது தவணை இன்னும் வரவில்லை, என்ன செய்ய வேண்டும்?") is None


def test_upload_frame_maps_columns() -> None:
    df = pd.DataFrame(
        [{"id": "x", "scheme": "pm_kisan", "question_ta": "கேள்வி", "completion": "பதில்", "context": "facts"}]
    )
    out = upload_frame(df)
    assert list(out.columns) == ["id", "scheme", "farmer_question", "kcc_original_answer", "scheme_facts"]
    assert out.iloc[0].to_dict() == {
        "id": "x",
        "scheme": "pm_kisan",
        "farmer_question": "கேள்வி",
        "kcc_original_answer": "பதில்",
        "scheme_facts": "facts",
    }


def test_stratified_sample_covers_every_scheme_and_respects_size() -> None:
    df = pd.DataFrame({"id": [str(i) for i in range(100)], "scheme": ["a"] * 80 + ["b"] * 15 + ["c"] * 5})
    sample = stratified_sample(df, 20)
    assert len(sample) <= 20
    assert set(sample["scheme"]) == {"a", "b", "c"}

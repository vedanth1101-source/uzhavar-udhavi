import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from assistant import Assistant  # noqa: E402

ROWS = [
    {"farmer_question": "PM-KISAN பணம் இன்னும் வரல, ஏன்?", "enhanced_completion": "eKYC முடிக்கவும்", "scheme": "pm_kisan"},
    {"farmer_question": "உளுந்து பயிர் காப்பீடு எப்படி செய்வது?", "enhanced_completion": "pmfby.gov.in", "scheme": "crop_insurance"},
    {"farmer_question": "சொட்டு நீர் பாசன மானியம் கிடைக்குமா?", "enhanced_completion": "100% மானியம்", "scheme": "micro_irrigation"},
]


def _assistant(tmp_path: Path) -> Assistant:
    path = tmp_path / "adapted.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ROWS), encoding="utf-8")
    return Assistant(dataset=path, client=object())  # client unused by retrieval


def test_retrieve_ranks_the_matching_question_first(tmp_path: Path) -> None:
    examples = _assistant(tmp_path).retrieve("எனக்கு PM-KISAN பணம் வரல", k=2)
    assert examples[0].scheme == "pm_kisan"
    assert examples[0].score > examples[1].score


def test_scheme_for_and_input_include_the_right_fact_sheet(tmp_path: Path) -> None:
    bot = _assistant(tmp_path)
    examples = bot.retrieve("பயிர் காப்பீடு செய்ய என்ன செய்யணும்?")
    scheme = bot.scheme_for(examples)
    assert scheme == "crop_insurance"
    text = bot.build_input("பயிர் காப்பீடு?", scheme, examples)
    assert "PMFBY" in text and "FARMER'S QUESTION" in text

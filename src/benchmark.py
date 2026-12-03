"""Benchmark on the held-out farmer questions (never adapted or used for retrieval).

Three answers per question:
  kcc_original  the Kisan Call Centre's original answer (the "before" data)
  base_model    the same hosted model with no dataset and no fact sheet
  assistant     our assistant: adapted dataset retrieval + fact sheet + Blueprint

A different hosted model judges each answer 0-10 with the farmer rubric, given the official fact
sheet and today's date (so true recent facts are not marked as invented), and picks the better of
base_model vs assistant in a position-randomised pairwise comparison.

Usage: python src/benchmark.py [--dataset data/adapted/full_adapted.jsonl] [--tag v2]
"""
import argparse
import json
import logging
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from adaption import Adaption

from assistant import ANSWER_MODEL, DEFAULT_DATASET, Assistant
from grounding import unsupported_numbers
from run_adaption import FARMER_RUBRIC, HOLDOUT_QUESTIONS_FILE, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
JUDGE_MODEL = "glm-5.2"
TODAY = "3 December 2026"
BASE_INSTRUCTIONS = "You help small farmers in Tamil Nadu with questions about government schemes. Answer in simple Tamil."
WORKERS = 4

log = logging.getLogger("benchmark")


def _json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError(f"No JSON object in judge output: {text[:200]!r}")
    return json.loads(match.group(0))


JUDGE_ATTEMPTS = 3


def _judge(client: Adaption, prompt: str, instructions: str | None = None) -> dict:
    """Call the judge; retry when it returns an empty or unparseable reply, then raise."""
    last: Exception | None = None
    for _ in range(JUDGE_ATTEMPTS):
        kwargs = {"model": JUDGE_MODEL, "input": prompt, "temperature": 0}
        if instructions:
            kwargs["instructions"] = instructions
        out = client.responses.create(**kwargs)
        try:
            return _json(out.output_text)
        except (ValueError, json.JSONDecodeError) as exc:
            last = exc
            log.warning("judge reply unusable, retrying: %s", exc)
    raise RuntimeError(f"Judge failed {JUDGE_ATTEMPTS} times") from last


def judge_score(client: Adaption, question: str, answer: str, facts: str) -> float:
    prompt = (
        f"Today is {TODAY}. OFFICIAL FACTS (verified, current):\n{facts}\n\n"
        f"QUESTION: {question}\n\nRESPONSE: {answer}\n\n"
        'Reply only as JSON: {"score": <0-10>}'
    )
    return float(_judge(client, prompt, FARMER_RUBRIC)["score"])


def judge_pair(client: Adaption, question: str, base: str, ours: str, facts: str, rng: random.Random) -> str:
    flipped = rng.random() < 0.5
    first, second = (ours, base) if flipped else (base, ours)
    prompt = (
        f"Today is {TODAY}. OFFICIAL FACTS (verified, current):\n{facts}\n\nQUESTION: {question}\n\n"
        f"ANSWER A:\n{first}\n\nANSWER B:\n{second}\n\n"
        "Which answer would better help this farmer (correct per the official facts, clear Tamil, concrete next step)? "
        'Reply only as JSON: {"winner": "A" | "B" | "tie"}'
    )
    winner = _judge(client, prompt)["winner"]
    if winner == "tie":
        return "tie"
    picked_first = winner == "A"
    return "assistant" if picked_first == flipped else "base_model"


def run_one(client: Adaption, bot: Assistant, row: pd.Series, seed: int) -> dict:
    question, facts = row["question_ta"], row["context"]
    base = client.responses.create(model=ANSWER_MODEL, instructions=BASE_INSTRUCTIONS, input=question, temperature=0.2)
    ours = bot.answer(question)
    answers = {"kcc_original": row["completion"], "base_model": base.output_text.strip(), "assistant": ours["answer"]}
    result = {"id": row["id"], "scheme": row["scheme"], "question": question, "retrieved_scheme": ours["scheme"]}
    for name, text in answers.items():
        result[f"{name}_answer"] = text
        result[f"{name}_score"] = judge_score(client, question, text, facts)
        result[f"{name}_unsupported_numbers"] = len(unsupported_numbers(text, f"{facts} {question}"))
    result["pairwise_winner"] = judge_pair(client, question, answers["base_model"], answers["assistant"], facts, random.Random(seed))
    return result


def summarise(df: pd.DataFrame) -> dict:
    summary = {"questions": len(df), "judge_model": JUDGE_MODEL, "answer_model": ANSWER_MODEL}
    for name in ("kcc_original", "base_model", "assistant"):
        summary[name] = {
            "mean_score": round(df[f"{name}_score"].mean(), 2),
            "fully_grounded_pct": round(100 * (df[f"{name}_unsupported_numbers"] == 0).mean(), 1),
        }
    wins = df["pairwise_winner"].value_counts().to_dict()
    summary["pairwise_vs_base"] = wins
    summary["assistant_win_rate_pct"] = round(100 * wins.get("assistant", 0) / len(df), 1)
    summary["scheme_routing_accuracy_pct"] = round(100 * (df["scheme"] == df["retrieved_scheme"]).mean(), 1)
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--tag", default="final")
    args = parser.parse_args()

    client = Adaption(timeout=240)
    bot = Assistant(dataset=args.dataset, client=client)
    holdout = read_jsonl(HOLDOUT_QUESTIONS_FILE)
    with ThreadPoolExecutor(WORKERS) as pool:
        results = list(pool.map(lambda pair: run_one(client, bot, pair[1], pair[0]), enumerate(r for _, r in holdout.iterrows())))
    df = pd.DataFrame(results)
    df.to_csv(RESULTS / f"benchmark_{args.tag}.csv", index=False, encoding="utf-8-sig")
    summary = summarise(df)
    (RESULTS / f"benchmark_{args.tag}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

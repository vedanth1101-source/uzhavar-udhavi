"""Uzhavar Udhavi: answer a Tamil farmer's scheme question with the adapted dataset + fact sheets.

Pipeline: retrieve the most similar adapted Q&A pairs (character n-gram cosine, no extra
dependencies) -> pick the scheme from those pairs -> answer with an Adaption hosted model using
the scheme fact sheet, the retrieved examples and the same Blueprint used to build the dataset.
"""
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from adaption import Adaption

from run_adaption import BLUEPRINT, FACTS_DIR

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "data" / "adapted" / "full_adapted.jsonl"
ANSWER_MODEL = "gemma-4-31b-it"
TOP_K = 3
NGRAM = 3


def _ngrams(text: str) -> Counter[str]:
    t = f" {' '.join(text.lower().split())} "
    return Counter(t[i : i + NGRAM] for i in range(len(t) - NGRAM + 1))


def _cosine(a: Counter[str], b: Counter[str]) -> float:
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    norm = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return dot / norm if norm else 0.0


@dataclass(frozen=True)
class Example:
    question: str
    answer: str
    scheme: str
    score: float


class Assistant:
    def __init__(self, dataset: Path = DEFAULT_DATASET, client: Adaption | None = None, model: str = ANSWER_MODEL):
        rows = [json.loads(line) for line in dataset.open(encoding="utf-8")]
        self._rows = [
            (r["farmer_question"], r["enhanced_completion"], r["scheme"], _ngrams(r["farmer_question"])) for r in rows
        ]
        self._facts = {p.stem: p.read_text(encoding="utf-8").strip() for p in FACTS_DIR.glob("*.md")}
        self._client = client or Adaption(timeout=240)
        self._model = model

    def retrieve(self, question: str, k: int = TOP_K) -> list[Example]:
        q = _ngrams(question)
        scored = sorted(((_cosine(q, grams), qq, a, s) for qq, a, s, grams in self._rows), reverse=True)[:k]
        return [Example(question=qq, answer=a, scheme=s, score=round(sc, 3)) for sc, qq, a, s in scored]

    def scheme_for(self, examples: list[Example]) -> str:
        votes = Counter()
        for ex in examples:
            votes[ex.scheme] += ex.score
        return votes.most_common(1)[0][0]

    def build_input(self, question: str, scheme: str, examples: list[Example]) -> str:
        shots = "\n\n".join(f"Example question: {ex.question}\nExample answer: {ex.answer}" for ex in examples)
        return (
            f"SCHEME FACTS (the only facts you may use):\n{self._facts[scheme]}\n\n"
            f"SIMILAR ANSWERED QUESTIONS (for style and coverage):\n{shots}\n\n"
            f"FARMER'S QUESTION:\n{question}"
        )

    def answer(self, question: str) -> dict:
        examples = self.retrieve(question)
        scheme = self.scheme_for(examples)
        response = self._client.responses.create(
            model=self._model, instructions=BLUEPRINT, input=self.build_input(question, scheme, examples), temperature=0.2
        )
        return {"answer": response.output_text.strip(), "scheme": scheme, "examples": examples}

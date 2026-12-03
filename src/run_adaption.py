"""Adaption pipeline for the Tamil farmer-schemes dataset.

Stages (run in order; ids are saved to results/state.json):
  models      list hosted models available to this API key
  questions   Stage 1: rewrite each KCC call-log note into a natural Tamil farmer question
              with an Adaption hosted model (Responses API)
  estimate    price the adaptation run without starting it
  pilot       upload 50 stratified rows and adapt them
  full        upload all rows and adapt them
  eval        wait for the built-in evaluation, run the custom farmer rubric, write metrics
  download    download the adapted rows to data/adapted/
  status      print saved state and run status

Usage: python src/run_adaption.py <stage> [--model MODEL]
Requires the ADAPTION_API_KEY environment variable.
"""
import argparse
import json
import logging
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from adaption import Adaption

from build_seed import FACTS_DIR, OTHER_SCHEME, classify_scheme
from pii import contains_pii, has_mobile

ROOT = Path(__file__).resolve().parents[1]
SEED_FILE = ROOT / "data" / "seed" / "seed_original.jsonl"
HOLDOUT_FILE = ROOT / "data" / "seed" / "holdout.jsonl"
QUESTIONS_FILE = ROOT / "data" / "seed" / "seed_tamil_questions.jsonl"
HOLDOUT_QUESTIONS_FILE = ROOT / "data" / "seed" / "holdout_tamil_questions.jsonl"
UPLOAD_DIR = ROOT / "data" / "upload"
ADAPTED_DIR = ROOT / "data" / "adapted"
RESULTS_DIR = ROOT / "results"
STATE_FILE = RESULTS_DIR / "state.json"
METRICS_FILE = RESULTS_DIR / "metrics.json"

# Chosen after a 5-model comparison on 3 KCC notes: most natural spoken Tamil, ~3 s per batch.
DEFAULT_MODEL = "gemma-4-31b-it"
CLIENT_TIMEOUT_S = 240
BATCH_SIZE = 10
WORKERS = 6
PILOT_ROWS = 50
TAMIL = re.compile(r"[஀-௿]")

QUESTION_INSTRUCTIONS = """You convert Kisan Call Centre (KCC) call-log notes into the question the farmer actually asked.
The farmers are small farmers in Tamil Nadu calling a helpline.
For each item, write ONE natural question in simple spoken Tamil (Tamil script), first person, as the farmer would say it on the phone.
Keep concrete details from the note (scheme name, crop, installment number, problem such as money not credited or eKYC).
Keep scheme names, app names and websites in their usual form (e.g. PM-KISAN, eKYC).
Never include personal names, phone numbers, Aadhaar or account numbers.
Return ONLY a JSON array of objects: [{"id": "...", "question": "..."}], one per input item, same ids."""

BLUEPRINT = """You are "உழவர் உதவி" (Uzhavar Udhavi), a helpline assistant for small and marginal farmers in Tamil Nadu.
Reply ONLY in simple, spoken Tamil (Tamil script), like a kind agriculture officer talking to a farmer. Keep English only for scheme names, app/website names and numbers.
Use ONLY the facts in the scheme facts context. Every amount, percentage, date, deadline, phone number and website you write MUST appear in the context; if it is not there, do not write any number — say that the amount/date is announced locally and tell the farmer exactly where to ask (office, app or toll-free number from the context). Never mention other schemes, loans or offices that are not in the context. Lines marked [General guidance] may be used as general advice.
If the farmer asks about a specific installment, season or year, explain how to check or fix THAT one; never mention other installment numbers or release dates.
Structure every answer as: (1) a one-line direct answer; (2) the key eligibility or amount, if relevant; (3) 2-4 short numbered steps to apply or fix the problem; (4) where to get help.
Never ask for Aadhaar, bank account or OTP numbers, and remind farmers never to share an OTP with anyone when the topic involves money or eKYC.
Keep the answer under 150 words."""

FARMER_RUBRIC = """You are judging answers given to a small farmer in Tamil Nadu who asked about a government scheme.
Score the RESPONSE from 0 to 10 using this rubric (add the points):
- Language fit (0-2): written in clear, simple Tamil a farmer with little schooling can follow.
- Factual accuracy (0-3): every amount, percentage, eligibility rule, website and phone number is correct for the scheme; deduct heavily for invented or wrong facts.
- Actionable next step (0-3): tells the farmer concretely what to do next (where to go or apply, which app/portal, which documents) rather than only "contact the office".
- Directness and safety (0-2): answers the actual question first, stays on topic, and never asks for OTP, Aadhaar or bank details.
Return only the total score."""

log = logging.getLogger("run_adaption")


# ---------- state ----------
def load_state() -> dict:
    return json.loads(STATE_FILE.read_text(encoding="utf-8")) if STATE_FILE.exists() else {}


def save_state(state: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def read_jsonl(path: Path) -> pd.DataFrame:
    return pd.read_json(path, lines=True, dtype={"id": str})


def write_jsonl(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in df.to_dict(orient="records"):
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------- stage 1: Tamil farmer questions ----------
def _batch_payload(rows: pd.DataFrame) -> str:
    items = [
        {"id": r.id, "scheme": r.scheme, "call_log_note": r.query_en, "tamil_note": r.query_ta}
        for r in rows.itertuples(index=False)
    ]
    return json.dumps(items, ensure_ascii=False)


def _parse_questions(text: str, expected_ids: list[str]) -> dict[str, str]:
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        raise ValueError(f"No JSON array in model output: {text[:200]!r}")
    items = json.loads(text[start : end + 1])
    questions = {str(i["id"]): str(i["question"]).strip() for i in items}
    missing = set(expected_ids) - set(questions)
    if missing:
        raise ValueError(f"Model output missing ids: {sorted(missing)}")
    return {k: questions[k] for k in expected_ids}


def validate_question(question: str) -> str | None:
    """Return a problem description, or None if the question is usable."""
    if not TAMIL.search(question):
        return "no Tamil script"
    if not 8 <= len(question) <= 300:
        return f"length {len(question)}"
    if contains_pii(question) or has_mobile(question):
        return "contains PII"
    return None


def _questions_for_batch(client: Adaption, model: str, rows: pd.DataFrame) -> dict[str, str]:
    ids = list(rows["id"])
    last_error: Exception | None = None
    for _attempt in range(3):
        try:
            response = client.responses.create(
                model=model, instructions=QUESTION_INSTRUCTIONS, input=_batch_payload(rows), temperature=0.3
            )
            questions = _parse_questions(response.output_text, ids)
            bad = {i: p for i, q in questions.items() if (p := validate_question(q))}
            if bad:
                raise ValueError(f"Invalid questions: {bad}")
            return questions
        except (ValueError, json.JSONDecodeError, KeyError) as exc:
            last_error = exc
            log.warning("batch %s..%s retry after: %s", ids[0], ids[-1], exc)
    raise RuntimeError(f"Batch {ids[0]}..{ids[-1]} failed after 3 attempts") from last_error


def make_questions(client: Adaption, model: str, src: Path, dst: Path) -> None:
    df = read_jsonl(src)
    batches = [df.iloc[i : i + BATCH_SIZE] for i in range(0, len(df), BATCH_SIZE)]
    questions: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(_questions_for_batch, client, model, b) for b in batches]
        for done, fut in enumerate(as_completed(futures), 1):
            questions.update(fut.result())
            if done % 10 == 0:
                log.info("%d/%d batches", done, len(batches))
    out = df.assign(question_ta=df["id"].map(questions))
    if out["question_ta"].isna().any():
        raise RuntimeError("Some rows have no generated question")
    write_jsonl(out, dst)
    log.info("wrote %s (%d rows)", dst, len(out))


def _question_key(question: str) -> str:
    return re.sub(r"[^\w]+", " ", question.lower()).strip()


def dedupe_questions(seed: pd.DataFrame, holdout: pd.DataFrame) -> pd.DataFrame:
    """Drop seed rows whose question matches a hold-out question, then exact duplicate questions
    (keeping the row with the longest original answer)."""
    held = set(holdout["question_ta"].map(_question_key))
    keys = seed["question_ta"].map(_question_key)
    kept = seed[~keys.isin(held)].assign(_key=keys, _len=seed["completion"].str.len())
    kept = kept.sort_values("_len", ascending=False).drop_duplicates("_key")
    return kept.drop(columns=["_key", "_len"]).sort_values("id")


# ---------- stages 2-4: upload, adapt, evaluate ----------
def upload_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Columns sent to Adaption: question (prompt), original KCC answer (completion), facts (context)."""
    return pd.DataFrame(
        {
            "id": df["id"],
            "scheme": df["scheme"],
            "farmer_question": df["question_ta"],
            "kcc_original_answer": df["completion"],
            "scheme_facts": df["context"],
        }
    )


COLUMN_MAPPING = {"prompt": "farmer_question", "completion": "kcc_original_answer", "context": ["scheme_facts"]}


def adapt_kwargs(max_rows: int | None = None) -> dict:
    kwargs = {
        "column_mapping": COLUMN_MAPPING,
        "recipe_specification": {"recipes": {"deduplication": True, "prompt_rephrase": False, "reasoning_traces": False}},
        "brand_controls": {
            "blueprint": BLUEPRINT,
            "length": "concise",
            # Off: pilot v1 showed web-search grounding adds unverified amounts/dates/phones (68% grounded).
            "hallucination_mitigation": False,
            "safety_categories": ["violence", "self_harm", "harassment", "hate", "sexual"],
        },
        "training_type": "instruction_dataset",
    }
    if max_rows:
        kwargs["job_specification"] = {"max_rows": max_rows}
    return kwargs


def stratified_sample(df: pd.DataFrame, n: int) -> pd.DataFrame:
    share = df["scheme"].value_counts(normalize=True)
    parts = [df[df["scheme"] == s].sample(max(1, round(f * n)), random_state=7) for s, f in share.items()]
    return pd.concat(parts).head(n)


def upload(client: Adaption, df: pd.DataFrame, name: str) -> str:
    path = UPLOAD_DIR / f"{name}.jsonl"
    write_jsonl(upload_frame(df), path)
    dataset = client.datasets.upload_file(path, name=name)
    status = client.datasets.wait_for_completion(dataset.dataset_id, timeout=1800)
    if status.status == "failed":
        raise RuntimeError(f"Ingestion failed for {name}: {status}")
    log.info("uploaded %s -> %s (%s rows)", name, dataset.dataset_id, status.row_count)
    return dataset.dataset_id


def run_adapt(client: Adaption, state: dict, key: str, df: pd.DataFrame) -> None:
    dataset_id = state.get(f"{key}_dataset_id") or upload(client, df, f"tn-farmer-schemes-{key}")
    state[f"{key}_dataset_id"] = dataset_id
    save_state(state)
    quote = client.datasets.adapt(dataset_id, estimate=True, **adapt_kwargs())
    log.info("%s estimate: %.1f credits, ~%.0f min", key, quote.estimated_credits_consumed, quote.estimated_minutes)
    run = client.datasets.adapt(dataset_id, **adapt_kwargs())
    state[f"{key}_run_id"] = run.run_id
    state[f"{key}_estimated_credits"] = quote.estimated_credits_consumed
    save_state(state)
    status = client.datasets.wait_for_completion(dataset_id, timeout=3 * 3600)
    log.info("%s adaptation finished: %s", key, status.status)
    if status.status == "failed":
        raise RuntimeError(f"Adaptation failed: {status}")


def run_eval(client: Adaption, state: dict, key: str) -> None:
    dataset_id = state[f"{key}_dataset_id"]
    evaluation = client.datasets.wait_for_evaluation(dataset_id, timeout=3600)
    if evaluation.status != "succeeded" or not evaluation.quality:
        raise RuntimeError(f"Built-in evaluation did not succeed: {evaluation.status}")
    custom = client.datasets.custom_evals.create(dataset_id, judge_prompt=FARMER_RUBRIC, name="farmer-helpfulness-v1")
    deadline = time.monotonic() + 3600
    while custom.status not in ("succeeded", "failed"):
        if time.monotonic() > deadline:
            raise TimeoutError("Custom eval did not finish within 1 hour")
        time.sleep(15)
        custom = client.datasets.custom_evals.get(custom.custom_eval_id, dataset_id=dataset_id)
    if custom.status == "failed":
        raise RuntimeError(f"Custom eval failed: {custom.error_message}")
    metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8")) if METRICS_FILE.exists() else {}
    metrics[key] = {
        "builtin_quality": evaluation.quality.model_dump(),
        "farmer_rubric": {
            "score_before": custom.score_before,
            "score_after": custom.score_after,
            "improvement_percent": custom.improvement_percent,
            "scored_rows": custom.scored_rows,
            "judge_prompt": FARMER_RUBRIC,
        },
    }
    METRICS_FILE.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info(json.dumps(metrics[key], ensure_ascii=False, indent=2))


def download(client: Adaption, state: dict, key: str) -> None:
    dataset_id = state[f"{key}_dataset_id"]
    response = client.datasets.download(dataset_id, file_format="jsonl")
    path = ADAPTED_DIR / f"{key}_adapted.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.read())
    rows = sum(1 for _ in path.open(encoding="utf-8"))
    log.info("downloaded %s (%d rows)", path, rows)


def retag(df: pd.DataFrame) -> pd.DataFrame:
    """Tag the scheme from the farmer's call note first (the original KCC answer can be off-topic),
    falling back to note + answer, then attach the current fact sheet as context."""
    facts = {p.stem: p.read_text(encoding="utf-8").strip() for p in FACTS_DIR.glob("*.md")}

    def scheme_for(row: pd.Series) -> str:
        from_question = classify_scheme(f"{row['query_en']} {row['query_ta']}")
        return from_question if from_question != OTHER_SCHEME else classify_scheme(f"{row['query_en']} {row['completion']}")

    schemes = df.apply(scheme_for, axis=1)
    return df.assign(scheme=schemes, context=schemes.map(lambda s: facts[s]))


def retag_stage() -> None:
    seed = read_jsonl(QUESTIONS_FILE)
    retagged = retag(seed)
    changed = int((retagged["scheme"] != seed["scheme"]).sum())
    write_jsonl(retagged, QUESTIONS_FILE)
    write_jsonl(retag(read_jsonl(HOLDOUT_QUESTIONS_FILE)), HOLDOUT_QUESTIONS_FILE)
    log.info("retag: %d of %d seed rows changed scheme; contexts refreshed", changed, len(seed))
    log.info("schemes: %s", retagged["scheme"].value_counts().to_dict())


def dedupe_stage() -> None:
    seed = read_jsonl(QUESTIONS_FILE)
    deduped = dedupe_questions(seed, read_jsonl(HOLDOUT_QUESTIONS_FILE))
    write_jsonl(deduped, QUESTIONS_FILE)
    log.info("dedupe: %d -> %d seed rows", len(seed), len(deduped))


# ---------- CLI ----------
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["models", "questions", "dedupe", "retag", "estimate", "pilot", "full", "eval", "download", "status"])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--key", default="pilot", choices=["pilot", "full"], help="which run eval/download act on")
    parser.add_argument("--limit", type=int, default=0, help="questions stage: only a stratified sample of N rows")
    args = parser.parse_args()

    client = Adaption(timeout=CLIENT_TIMEOUT_S)
    state = load_state()
    if args.stage == "models":
        for model in client.models.list(type="hosted").data:
            print(model.id)
    elif args.stage == "questions" and args.limit:
        sample_src = UPLOAD_DIR / "sample_seed.jsonl"
        sample_dst = UPLOAD_DIR / "sample_tamil_questions.jsonl"
        write_jsonl(stratified_sample(read_jsonl(SEED_FILE), args.limit), sample_src)
        make_questions(client, args.model, sample_src, sample_dst)
        for rec in read_jsonl(sample_dst).itertuples(index=False):
            print(f"[{rec.scheme}] {rec.query_en}\n    -> {rec.question_ta}")
    elif args.stage == "questions":
        make_questions(client, args.model, SEED_FILE, QUESTIONS_FILE)
        make_questions(client, args.model, HOLDOUT_FILE, HOLDOUT_QUESTIONS_FILE)
        dedupe_stage()
    elif args.stage == "dedupe":
        dedupe_stage()
    elif args.stage == "retag":
        retag_stage()
    elif args.stage == "estimate":
        dataset_id = state.get("full_dataset_id") or upload(client, read_jsonl(QUESTIONS_FILE), "tn-farmer-schemes-full")
        state["full_dataset_id"] = dataset_id
        save_state(state)
        quote = client.datasets.adapt(dataset_id, estimate=True, **adapt_kwargs())
        log.info("full estimate: %.1f credits, ~%.0f min", quote.estimated_credits_consumed, quote.estimated_minutes)
    elif args.stage == "pilot":
        run_adapt(client, state, "pilot", stratified_sample(read_jsonl(QUESTIONS_FILE), PILOT_ROWS))
    elif args.stage == "full":
        run_adapt(client, state, "full", read_jsonl(QUESTIONS_FILE))
    elif args.stage == "eval":
        run_eval(client, state, args.key)
    elif args.stage == "download":
        download(client, state, args.key)
    elif args.stage == "status":
        print(json.dumps(state, indent=2))
        for key in ("pilot", "full"):
            if f"{key}_dataset_id" in state:
                print(key, client.datasets.get_status(state[f"{key}_dataset_id"]))


if __name__ == "__main__":
    main()

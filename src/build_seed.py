"""Build the original (seed) dataset and the held-out benchmark from KCC Tamil Nadu rows.

Steps:
1. Keep scheme-related calls: QueryType "Government Schemes" or "Crop Insurance",
   plus other QueryTypes whose text names a scheme, subsidy or farm loan.
2. Split the Tamil answer note "கேள்வி: ... பதில்: ..." into a Tamil question and answer.
3. Drop empty answers and answers naming an individual's mobile number; mask other numbers.
4. Tag each row with a scheme, deduplicate on the normalised prompt, cap dominant schemes.
5. Hold out a stratified benchmark set that is never sent for adaptation or training.

Usage:
    python src/build_seed.py          # build
    python src/build_seed.py --check  # validate the built files
"""
import argparse
import json
import logging
import re
import sys
from pathlib import Path

import pandas as pd

from pii import contains_pii, has_mobile, scrub

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "kcc_tamilnadu.parquet"
SEED_DIR = ROOT / "data" / "seed"
FACTS_DIR = ROOT / "data" / "facts"
SEED_FILE = SEED_DIR / "seed_original.jsonl"
HOLDOUT_FILE = SEED_DIR / "holdout.jsonl"
STATS_FILE = SEED_DIR / "stats.json"

RANDOM_STATE = 42
HOLDOUT_SIZE = 40
SCHEME_CAP = {"pm_kisan": 300}
MIN_ANSWER_CHARS = 4
CORE_QUERY_TYPES = {"Government Schemes", "Crop Insurance"}
SCHEME_HINT = re.compile(
    r"scheme|subsidy|kisan|insurance|credit card|loan|pmfby|soil health|திட்ட|மானிய|காப்பீடு|கடன்",
    re.IGNORECASE,
)

# Order matters: the first matching scheme wins.
SCHEME_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("pm_kisan_maandhan", re.compile(r"maa?n[\s-]*dhan|pm[\s-]*kmy|மான்[\s-]*தன்|மன்[\s-]*தன்", re.I)),
    ("pm_kisan", re.compile(r"pm[\s.-]*kis+h?an|samm?aa?n\s*nid+hi|samman|சம்ம?ா?ன்|கிசான்\s*சம்|கிஷன்", re.I)),
    ("crop_insurance", re.compile(r"crop\s*insurance|pmfby|fasal\s*bima|பயிர்\s*காப்பீ", re.I)),
    ("kisan_credit_card", re.compile(r"kisan\s*cr?e?dit|cr?e?dit\s*card|\bkcc\b|crop\s*loan|கடன்\s*அட்டை|பயிர்\s*கடன்|loan|கடன்", re.I)),
    ("micro_irrigation", re.compile(r"drip|sprinkler|micro\s*irrigation|சொட்டு\s*நீர்|தெளிப்பு\s*நீர்", re.I)),
    ("solar_pump", re.compile(r"solar|சோலார்|சூரிய", re.I)),
    ("soil_health_card", re.compile(r"soil\s*(health|test)|மண்\s*(பரிசோதனை|வள)", re.I)),
    ("farm_machinery", re.compile(r"machin|tractor|tiller|implement|sprayer|weeder|harvester|cutter|இயந்திர|டிராக்டர|தெளிப்பான்", re.I)),
    ("horticulture_subsidy", re.compile(r"horticult|nursery|தோட்டக்கலை|நாற்றங்கால்", re.I)),
    ("livestock_fisheries", re.compile(r"cattle|cow|goat|poultry|veterinar|fish|dairy|கால்நடை|மீன்|கோழி|ஆடு|மாடு", re.I)),
]
OTHER_SCHEME = "other_scheme"
# Phone-directory lookups ("X office contact number") carry no scheme guidance once numbers are masked.
DIRECTORY_QUERY = re.compile(r"contact|phone|number|\bno\b|address|located|where\s+is", re.IGNORECASE)
TOPIC_TERMS = re.compile(r"subsid|scheme|insurance|loan|kisan|yojana|relief|certificat|திட்ட|மானிய|காப்பீடு|கடன்", re.I)
CORRUPTED = re.compile(r"\?{3,}")

_QA_SPLIT = re.compile(r"கேள்வி\s*[:;：]\s*(?P<q>.*?)\s*பதில்\s*[:;：]?\s*(?P<a>.*)", re.DOTALL)
_EMPTY_ANSWERS = {"na", "n/a", "nil", "-", "--", "ok"}
_LEADING_VERB = re.compile(r"^\s*(asking|asked)\s+(about|for|regarding)\s+", re.IGNORECASE)

log = logging.getLogger("build_seed")


def classify_scheme(text: str) -> str:
    for name, pattern in SCHEME_PATTERNS:
        if pattern.search(text):
            return name
    return OTHER_SCHEME


def split_tamil_note(note: str) -> tuple[str | None, str]:
    """Split 'கேள்வி: <q> பதில்: <a>' into (q, a); return (None, note) if not in that form."""
    cleaned = note.strip().lstrip("-").strip()
    match = _QA_SPLIT.search(cleaned)
    if not match:
        return None, cleaned
    question = match.group("q").strip(" .") or None
    return question, match.group("a").strip()


def normalise(text: str) -> str:
    text = _LEADING_VERB.sub("", text.lower())
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def is_empty_answer(answer: str) -> bool:
    return len(answer.strip()) < MIN_ANSWER_CHARS or answer.strip().lower() in _EMPTY_ANSWERS


def select_scheme_rows(df: pd.DataFrame) -> pd.DataFrame:
    core = df["QueryType"].isin(CORE_QUERY_TYPES)
    hinted = df["QueryText"].fillna("").str.contains(SCHEME_HINT)
    return df[core | hinted].copy()


def to_records(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    dropped = {"empty_answer": 0, "mobile_number": 0, "corrupted_text": 0, "directory_lookup": 0, "off_topic": 0}
    rows = []
    for raw in df.itertuples(index=False):
        query_en = str(raw.QueryText or "").strip()
        note = str(raw.KccAns or "").strip()
        query_ta, answer = split_tamil_note(note)
        if is_empty_answer(answer):
            dropped["empty_answer"] += 1
            continue
        if has_mobile(note):
            dropped["mobile_number"] += 1
            continue
        if CORRUPTED.search(note) or CORRUPTED.search(query_en):
            dropped["corrupted_text"] += 1
            continue
        scheme = classify_scheme(f"{query_en} {note}")
        question_text = f"{query_en} {query_ta or ''}"
        if DIRECTORY_QUERY.search(query_en) and not TOPIC_TERMS.search(question_text):
            dropped["directory_lookup"] += 1
            continue
        if scheme == OTHER_SCHEME and not TOPIC_TERMS.search(question_text):
            dropped["off_topic"] += 1
            continue
        prompt = query_ta if query_ta else query_en
        rows.append(
            {
                "scheme": scheme,
                "query_en": scrub(query_en),
                "query_ta": scrub(query_ta) if query_ta else "",
                "prompt": scrub(prompt),
                "completion": scrub(answer),
                "district": str(raw.DistrictName or "").title(),
                "year": int(raw.year),
                "query_type": str(raw.QueryType),
            }
        )
    return pd.DataFrame(rows), dropped


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per normalised prompt, preferring the most informative (longest) answer."""
    df = df.assign(_key=df["prompt"].map(normalise), _len=df["completion"].str.len())
    df = df.sort_values("_len", ascending=False).drop_duplicates("_key")
    return df.drop(columns=["_len"])


def cap_schemes(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for scheme, group in df.groupby("scheme"):
        cap = SCHEME_CAP.get(scheme)
        parts.append(group.sample(cap, random_state=RANDOM_STATE) if cap and len(group) > cap else group)
    return pd.concat(parts)


def split_holdout(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified hold-out: share of HOLDOUT_SIZE per scheme, at least 1 for schemes with 10+ rows."""
    share = df["scheme"].value_counts(normalize=True)
    picks = []
    for scheme, frac in share.items():
        group = df[df["scheme"] == scheme]
        if len(group) < 10:
            continue
        n = max(1, round(frac * HOLDOUT_SIZE))
        picks.append(group.sample(n, random_state=RANDOM_STATE))
    holdout = pd.concat(picks)
    seed = df.drop(index=holdout.index)
    # Also remove any seed row whose normalised prompt matches a hold-out prompt.
    seed = seed[~seed["_key"].isin(set(holdout["_key"]))]
    return seed, holdout


def attach_context(df: pd.DataFrame) -> pd.DataFrame:
    facts = {p.stem: p.read_text(encoding="utf-8").strip() for p in FACTS_DIR.glob("*.md")}
    return df.assign(context=df["scheme"].map(lambda s: facts.get(s, "")))


def write_jsonl(df: pd.DataFrame, path: Path) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for rec in df.to_dict(orient="records"):
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build() -> None:
    raw = pd.read_parquet(RAW_FILE)
    selected = select_scheme_rows(raw)
    records, dropped = to_records(selected)
    unique = deduplicate(records)
    capped = cap_schemes(unique)
    seed, holdout = split_holdout(capped)
    seed = attach_context(seed.drop(columns=["_key"]))
    holdout = attach_context(holdout.drop(columns=["_key"]))
    seed = seed.sort_values(["scheme", "year"]).reset_index(drop=True)
    seed.insert(0, "id", [f"kcc-tn-{i:04d}" for i in range(len(seed))])
    holdout = holdout.reset_index(drop=True)
    holdout.insert(0, "id", [f"holdout-{i:03d}" for i in range(len(holdout))])

    SEED_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(seed, SEED_FILE)
    write_jsonl(holdout, HOLDOUT_FILE)
    seed.to_csv(SEED_DIR / "seed_original.csv", index=False, encoding="utf-8-sig")

    stats = {
        "tamil_nadu_rows": int(len(raw)),
        "scheme_related_rows": int(len(selected)),
        "scheme_related_share_pct": round(100 * len(selected) / len(raw), 1),
        "dropped": dropped,
        "after_dedup": int(len(unique)),
        "after_cap": int(len(capped)),
        "seed_rows": int(len(seed)),
        "holdout_rows": int(len(holdout)),
        "seed_by_scheme": seed["scheme"].value_counts().to_dict(),
        "holdout_by_scheme": holdout["scheme"].value_counts().to_dict(),
        "seed_with_tamil_question": int((seed["query_ta"] != "").sum()),
        "years": [int(seed["year"].min()), int(seed["year"].max())],
    }
    STATS_FILE.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info(json.dumps(stats, ensure_ascii=False, indent=2))


def check() -> None:
    required = {"id", "scheme", "query_en", "query_ta", "prompt", "completion", "context", "district", "year"}
    seed = pd.read_json(SEED_FILE, lines=True)
    holdout = pd.read_json(HOLDOUT_FILE, lines=True)
    problems = []
    for name, df in (("seed", seed), ("holdout", holdout)):
        missing = required - set(df.columns)
        if missing:
            problems.append(f"{name}: missing columns {sorted(missing)}")
        if df["prompt"].str.strip().eq("").any():
            problems.append(f"{name}: empty prompts")
        if df["completion"].map(is_empty_answer).any():
            problems.append(f"{name}: empty completions")
        for col in ("prompt", "completion", "query_en", "query_ta"):
            leaks = df[col].map(contains_pii) | df[col].map(has_mobile)
            if leaks.any():
                problems.append(f"{name}: {int(leaks.sum())} PII matches in {col}")
    overlap = set(seed["prompt"].map(normalise)) & set(holdout["prompt"].map(normalise))
    if overlap:
        problems.append(f"{len(overlap)} hold-out prompts also appear in the seed")
    no_context = int(seed["context"].fillna("").eq("").sum())
    log.info("seed=%d holdout=%d rows without fact-sheet context=%d", len(seed), len(holdout), no_context)
    if problems:
        raise SystemExit("CHECK FAILED:\n- " + "\n- ".join(problems))
    log.info("CHECK PASSED")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="validate built files instead of building")
    args = parser.parse_args()
    check() if args.check else build()


if __name__ == "__main__":
    main()

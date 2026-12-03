# Data card: Tamil Nadu farmer scheme Q&A (Tamil)

**Task:** instruction tuning (single-turn question → answer) for a Tamil assistant that explains government schemes to small and marginal farmers in Tamil Nadu.
**Language:** Tamil (Tamil script); scheme names, apps, websites and numbers in their usual English form.
**Size:** 1,069 training rows + 38 held-out benchmark questions (never adapted or retrieved from).

## Files
| File | What it is |
|---|---|
| `data/seed/seed_original.jsonl` | **Original dataset**: cleaned KCC rows (English call note, Tamil note-question, original KCC answer, scheme, district, year) |
| `data/seed/seed_tamil_questions.jsonl` | Original rows + the farmer's question rewritten in spoken Tamil (`question_ta`) + scheme fact sheet (`context`) — the file uploaded to Adaption |
| `data/adapted/full_adapted.jsonl` | **Improved dataset** (Adaption output): `farmer_question`, `enhanced_completion` (new Tamil answer), `kcc_original_answer`, `scheme`, `scheme_facts` |
| `data/seed/holdout_tamil_questions.jsonl` | 38 held-out real questions for the benchmark |
| `data/facts/*.md` | 11 scheme fact sheets with official source URLs |

## How it was built
1. **Source:** 44,629 Tamil Nadu Kisan Call Centre transcripts (2009–2023). 3,502 (7.8%) are about government schemes, subsidies or farm loans.
2. **Cleaning** (`src/build_seed.py`): dropped 136 answers naming an individual's mobile number, 114 with corrupted text, 239 phone-directory lookups, 174 off-topic and 15 empty answers; masked remaining phone/ID numbers (public toll-free numbers kept); deduplicated; capped PM-KISAN at 300 rows; held out a stratified benchmark set.
3. **Questions** (`src/run_adaption.py questions`): each English call note was rewritten into the question the farmer would ask in spoken Tamil by an Adaption hosted model (gemma-4-31b-it, chosen after comparing 5 models). Duplicates and any question matching a held-out question were removed (1,106 → 1,069).
4. **Answers** (`src/run_adaption.py full`): Adaption Adaptive Data with prompt = farmer question, completion = original KCC answer, context = scheme fact sheet; Blueprint (spoken Tamil, facts-only, direct answer → eligibility/amount → 2–4 steps → where to get help, OTP warning); deduplication on; safety review on all five categories; web-search grounding **off** (see README for why).

## Scheme coverage (training rows)
PM-KISAN 269 · other schemes 201 · crop insurance (PMFBY) 196 · Kisan Credit Card 149 · farm machinery 85 · micro irrigation 52 · horticulture 37 · solar pumps 28 · livestock & fisheries 27 · PM-KMY pension 20 · Soil Health Card 5.

## Known limitations
- Questions come from call-centre logs written by agents, not recordings of farmers; the Tamil questions are model rewrites of those notes (a native-speaker sample review is reported in the README).
- Answers are model-generated; only a sample was reviewed by hand. Facts are limited to what the 11 fact sheets cover — for anything else the answer tells the farmer where to ask instead of giving a number.
- Scheme rules change (amounts, deadlines). Facts were checked 2–3 Dec 2026; the dataset deliberately avoids dated facts such as "the latest installment".
- Soil Health Card (5 rows) and PM-KMY (20 rows) are thinly covered.
- No personal data. The automated scan (`src/pii.py`) finds no personal phone, ID or email in the training data. Its only matches are document IDs inside two pib.gov.in URLs (Soil Health Card fact sheet), one public institute landline in the archived web-search pilot (`pilot_v1_websearch_adapted.jsonl`, kept unchanged as evidence for Decision 1), and the official pmkisan-iac@gov.in address written by the plain baseline model in `results/benchmark_v2.csv`.

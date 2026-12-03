# உழவர் உதவி · Uzhavar Udhavi
### A Tamil instruction dataset and assistant that explains government schemes to Tamil Nadu farmers

**Adaption Dataset Challenge entry** · Built with Adaption Adaptive Data, Blueprint, custom evals and hosted inference
**Team:** Vedanth M S ([vedanth1101-source](https://github.com/vedanth1101-source)) (solo)
**Demo video:** _TODO: YouTube link_

---

## 1. The problem, the users, and why it matters

Small and marginal farmers in Tamil Nadu call the government's **Kisan Call Centre (1800-180-1551)** for help. Among 44,629 Tamil Nadu calls in the public KCC transcripts (2009–2023), **3,502 (7.8%) are about government schemes, subsidies or farm loans**: "my PM-KISAN money hasn't come", "how do I insure my black gram crop", "is there a subsidy for drip irrigation".

The recorded answers to those calls rarely help. The most common answer is some form of *"அருகில் உள்ள வேளாண் அதிகாரியை அணுகவும்"* ("contact the nearest agriculture officer"). Others are `NA`, an English note like *"Recommended contact to nationalized bank"*, or a phone number. The median original answer is 63 characters long, and it usually gives no amount, no eligibility rule and no way to apply.

**Users:** Tamil-speaking small farmers with limited schooling, and the extension workers and helpline agents who answer them.
**Goal:** an instruction dataset (and a working assistant trained on it) that answers in spoken Tamil, states only verified facts, and always gives the farmer a concrete next step.

## 2. The dataset: what it is and how Adaption was used

| | Original (KCC) | Improved (this dataset) |
|---|---|---|
| Rows | 1,069 real farmer calls | 1,069 (same calls) + 38 held-out for testing |
| Question | English agent note ("asking about PM Kisan installment status") | The farmer's question in spoken Tamil |
| Answer | Median 63 characters, mostly "contact the office" | Median 760 characters: direct answer → eligibility/amount → 2–4 steps → where to get help → OTP-safety warning |
| Facts | Unverified, often absent | Grounded in 11 official fact sheets; **99.1%** of answers contain no unsupported number |
| Personal data | Officials' names and mobile numbers | None: rows with personal mobile numbers dropped, other numbers masked, public helplines kept (automated scan, see DATA_CARD) |

**Pipeline** (all code in `src/`, every step reproducible):

```
KCC transcripts (data.gov.in) ─► build_seed.py ─► 1,106 clean scheme calls + 38 held-out
   drop 136 rows naming an official's mobile number, 114 corrupted, 239 phone-directory lookups,
   174 off-topic, 15 empty; mask remaining numbers; dedupe; cap PM-KISAN

Adaption hosted model (gemma-4-31b-it) ─► call note → farmer's question in spoken Tamil
   (5 hosted models compared on the same notes; Gemma wrote the most natural spoken Tamil)
   dedupe + remove any question matching the held-out set → 1,069 rows

Official sources ─► data/facts/*.md: 11 scheme fact sheets, every fact with its source URL
   (pmkisan.gov.in, PIB releases, TN Agricultural Engineering & Horticulture depts, TN citizen charter 2026-27)

Adaption Adaptive Data ─► prompt = farmer question, completion = KCC answer, context = fact sheet
   Blueprint: spoken Tamil, facts-only, fixed answer structure, OTP warning · dedup recipe · safety review (5 categories)

Adaption evaluation ─► built-in quality score + custom farmer rubric (custom_evals) + our grounding check
```

**Adaption features used:** Adaptive Data (column mapping with context, deduplication recipe, Blueprint brand control, length control, safety classification, cost estimates), the built-in before/after evaluation, **custom-rubric evals** (`datasets.custom_evals`), and **hosted inference** (Responses API) for question rewriting, the assistant and the benchmark judge.

### Before → after examples

**PM-KISAN.** *Farmer:* PM-KISAN சம்மன் நிதி யோஜனா திட்டம் பற்றி தெரிஞ்சுக்க முடியுமா?
- **Before:** தொடர்புக்கு உங்களது வட்டார வேளாண் துறை அதிகாரியை அணுகவும். *(contact your block agriculture officer)*
- **After:** ஆம், PM-KISAN திட்டத்தின் கீழ் ஆண்டுக்கு ரூ. 6,000 மூன்று தவணைகளாக (தலா ரூ. 2,000) நேரடியாக வங்கிக் கணக்கில் வரும். 1. pmkisan.gov.in, PM-KISAN செயலி அல்லது CSC (e-Sevai) மையத்தில் பதிவு… 2. ஆதார், பட்டா, ஆதாருடன் இணைக்கப்பட்ட வங்கிக் கணக்கு… 3. eKYC கட்டாயம்… 4. "Know Your Status"… உதவிக்கு 155261 அல்லது 1800-180-1551… OTP எண்ணைப் பகிர வேண்டாம்.

**Crop insurance.** *Farmer:* PMFBY பயிர் காப்பீடு திட்டம் பற்றி சொல்ல முடியுமா?
- **Before:** Recommended for Refer to http://agriinsurance.gov.in/Login.aspx
- **After:** …காரீஃப் பருவத்தில் 2% மட்டுமே பிரீமியம்; ரபி பருவத்தில் 1.5%… 1. வங்கி, CSC அல்லது pmfby.gov.in மூலம் பருவக் கடைசி தேதிக்குள் விண்ணப்பிக்கவும் 2. ஆதார், வங்கி பாஸ்புக், பட்டா/சிட்டா/அடங்கல் 3. பயிர் சேதாரம் ஏற்பட்டால் 14447… OTP-ஐ யாருடனும் பகிர வேண்டாம்.

## 3. Measured improvement

All numbers below come from files in `results/`.

**Dataset level** (all 1,069 rows; Adaption evals sample 100 rows):

| Measure | Before | After | Change | Source |
|---|---|---|---|---|
| Farmer rubric, Adaption custom eval (0–10: Tamil fit, factual accuracy, actionable step, safety) | 2.16 | **5.14** | **+138%** | `metrics.json` |
| Adaption built-in completion quality | 2.05 | 2.80 | +37% | `metrics.json` |
| Adaption built-in overall score | 4.0 (D) | 4.4 (D) | +10% | `metrics.json` |
| Answers with every number backed by an official fact sheet | 82.3%* | **99.1%** | | `src/grounding.py` |
| Fact-bearing numbers per dataset (amounts, %, phone, dates) | 470 | 2,968 | 6.3× more facts, 99.5% supported | `src/grounding.py` |

\* The original answers look "grounded" mainly because most contain no facts at all.

**Model level: held-out benchmark** (`src/benchmark.py`, `results/benchmark_v2_summary.json`). These are 38 real farmer questions that were never adapted or retrieved from. Each was answered three ways and scored by a different model (`glm-5.2`), which was given the official fact sheet and today's date:

| Answer source | Rubric score (0–10) | Head-to-head vs plain model |
|---|---|---|
| Original KCC answer | 2.82 | — |
| Plain model (same `gemma-4-31b-it`, no dataset) | 6.79 | — |
| **Uzhavar Udhavi** (retrieval over our dataset + fact sheet + Blueprint) | **8.82** | **wins 33 / 38 (86.8%)** |

**Native-speaker check:** a native Tamil speaker reviewed 30 randomly sampled questions against their original call notes, checking that each kept the same meaning, read as natural spoken Tamil, kept the details (scheme, crop, installment, problem) and contained nothing private. **All 30 passed; no corrections were needed** (`results/review_questions.csv`).

## 4. Decisions, results and limits

**Decision 1: web-search grounding off, verified fact sheets on.** In the first 50-row pilot, Adaption's web-search grounding (`hallucination_mitigation`) made answers more specific, and that run got the only **C** grade from the built-in evaluator. But 32% of its answers contained numbers we could not verify: a guessed insurance deadline, pump-subsidy caps, a district landline, an unannounced scheme extension. A farmer acting on a wrong deadline loses money. We switched web search off and grounded answers in official fact sheets: grounding rose from 68% to 96% in the pilot and 99.1% on the full set, while the built-in grade stayed **D**.

| Variant (same 50 rows) | Built-in grade | Answers fully backed by official facts |
|---|---|---|
| Web search on | C (5.1) | 68% |
| Facts only, Tamil (**chosen**) | D (4.8) | 96% |
| Facts only, English (control) | D (4.0) | n/a |

The English control shows the low built-in grade is **not** a Tamil-language effect: the same answers in English score no higher. Our reading is that the built-in score rewards confident specifics, which we deliberately withhold when a fact is unverified. We report it as measured and let the farmer rubric and the benchmark show usefulness.

**Decision 2: no dated facts.** The first full run cited "the 24th PM-KISAN installment, released 30 Oct 2026". That is true (pmkisan.gov.in), but LLM judges marked it as invented, and it confused farmers who asked about older installments. We removed dated facts and added a Blueprint rule: answer about the installment asked, never another. Answers mentioning it fell from 100 to 1.

**Decision 3: tag by the question, not the old answer.** Some original KCC answers were off-topic (a banana crop-insurance question answered with the pension scheme). Scheme tags now come from the farmer's question first (8 rows re-tagged).

**Decision 4: one model for questions, chosen by comparison.** Five Adaption hosted models were compared on the same call notes. `qwen3.5-397b` returned empty output or took 37 s per batch; `gemma-4-31b-it` produced the most natural spoken Tamil in about 3 s.

**Limits**
- Questions are rewrites of call-centre notes, not farmers' own words; the answers are model-generated, and only a sample was hand-reviewed.
- Coverage is uneven: Soil Health Card (5 rows) and PM-KMY (20) are thin; "other schemes" (201 rows, e.g. sericulture, fencing) have no dedicated fact sheet, so those answers point the farmer to the right office instead of giving amounts.
- Scheme tagging is keyword-based and sometimes wrong. Example: a solar **dryer** question was tagged "solar pump", so the answer explains pump subsidies (it does say dryers are not covered). In the benchmark the assistant routed 78.9% of questions to the correct scheme.
- Scheme rules change; facts were checked on 2–3 Dec 2026.
- We did not fine-tune a model (AutoScientist) in this submission; the assistant uses retrieval over the dataset plus the fact sheets.

## Run it yourself

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # Python 3.12
pytest tests/                                     # 35 tests: PII scrubbing, seed building, grounding, assistant
python src/fetch_kcc.py                           # download KCC transcripts, keep Tamil Nadu
python src/build_seed.py && python src/build_seed.py --check
# needs ADAPTION_API_KEY
python src/run_adaption.py questions              # Tamil farmer questions (+ dedupe)
python src/run_adaption.py retag                  # question-first scheme tags, refresh fact sheets
python src/run_adaption.py estimate               # price the run
python src/run_adaption.py full && python src/run_adaption.py download --key full && python src/run_adaption.py eval --key full
python src/benchmark.py --tag v2                  # held-out benchmark
python demo/app.py                                # Gradio demo at http://127.0.0.1:7860
```

See `DATA_CARD.md` for files and fields, and `LICENSE-DATA.md` for sources and licences.

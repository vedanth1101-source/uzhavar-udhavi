"""Experiment: does Adaption's built-in evaluator score English answers higher than Tamil ones?
Same 50 pilot rows, same facts and Blueprint, only the answer language changed to English."""
import json, sys
sys.path.insert(0, sys.argv[1])
import run_adaption as ra
from adaption import Adaption

ROOT = ra.ROOT
c = Adaption(timeout=240)
pilot = ra.read_jsonl(ROOT / "data" / "adapted" / "pilot_adapted.jsonl")
ids = set(pilot["id"])
seed = ra.read_jsonl(ra.QUESTIONS_FILE)
rows = seed[seed["id"].isin(ids)]
print("rows", len(rows))
blueprint_en = ra.BLUEPRINT.replace(
    "Reply ONLY in simple, spoken Tamil (Tamil script), like a kind agriculture officer talking to a farmer. Keep English only for scheme names, app/website names and numbers.",
    "Reply ONLY in simple English, like a kind agriculture officer talking to a farmer.")
assert blueprint_en != ra.BLUEPRINT
ra.BLUEPRINT = blueprint_en
dataset_id = ra.upload(c, rows, "tn-farmer-schemes-exp-english")
kw = ra.adapt_kwargs()
c.datasets.adapt(dataset_id, **kw)
st = c.datasets.wait_for_completion(dataset_id, timeout=3 * 3600)
print("adapt", st.status)
e = c.datasets.wait_for_evaluation(dataset_id, timeout=3600)
s = (e.raw_results or {}).get("summary", {})
qa = (e.raw_results or {}).get("quality_after", {})
res = {"dataset_id": dataset_id, "score": [e.quality.score_before, e.quality.score_after], "grade": [e.quality.grade_before, e.quality.grade_after],
       "completion": [s["completion_quality"]["before"], s["completion_quality"]["after"]], "median_completion_after": qa.get("median_completion_quality")}
print(json.dumps(res))
(ROOT / "results" / "experiment_english_eval.json").write_text(json.dumps(res, indent=2))

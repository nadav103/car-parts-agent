"""Score saved evaluation runs again with the current is_correct, WITHOUT calling the model again.

Why: after the first runs we found two bugs in the success rule (refusals and questions it did not
recognise, see DECLINE_WORDS and QUESTION_MARKS in run_eval.py). The answers are saved, so we can score
them again. Only clarify and no_answer questions are scored again; the other types keep their score.
Both numbers (first rule and fixed rule) go in the report.

Usage: python -m eval.rescore eval/results/<file>.json
"""
import json
import sys
from pathlib import Path

from eval.run_eval import HERE, failure_kind, is_correct, wilson

QUESTIONS = {q["id"]: q for q in json.loads((HERE / "questions.json").read_text(encoding="utf-8"))}
TYPES = ("regular", "edge", "open", "clarify", "no_answer", "inject")


def summary(runs):
    c, n = sum(r["correct"] for r in runs), len(runs)
    lo, hi = wilson(c, n)
    return {"c": c, "R": n, "wilson95": [round(lo, 3), round(hi, 3)]}


def rescore(data):
    runs = []
    for r in data["runs"]:
        r = dict(r)
        q = QUESTIONS[r["id"]]
        if q["type"] in ("clarify", "no_answer") and not r["error"]:
            out = {"answer": r["answer"] or "", "steps": r["steps"], "pending": []}
            r["correct"] = is_correct(q, out)
            r["failure"] = None if r["correct"] else failure_kind(q, out)
        runs.append(r)
    return {**data, "rule": "fixed (2026-12-25)", "runs": runs, "overall": summary(runs),
            "by_type": {t: summary([r for r in runs if r["type"] == t]) for t in TYPES}}


def main():
    path = Path(sys.argv[1])
    old = json.loads(path.read_text(encoding="utf-8"))
    new = rescore(old)
    out = path.with_name(path.stem + "_rescored.json")
    out.write_text(json.dumps(new, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{old['model']}: first rule {old['overall']['c']}/{old['overall']['R']} {old['overall']['wilson95']}"
          f"  ->  fixed rule {new['overall']['c']}/{new['overall']['R']} {new['overall']['wilson95']}")
    for t in TYPES:
        a, b = old["by_type"][t], new["by_type"][t]
        print(f"  {t:10s} {a['c']}/{a['R']}  ->  {b['c']}/{b['R']}  {b['wilson95']}")
    print("  still failing:", [(r["id"], r["failure"] or r["error"][:40]) for r in new["runs"] if not r["correct"]])
    print("saved", out)


if __name__ == "__main__":
    main()

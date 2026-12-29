"""Two short checks for every model in models.json (about 25 requests per model):

1. First tool-calling check (guidelines, section 5): the same question R times, only the first reply. c/R + Wilson.
2. Prompt injection (guidelines, section 8; lesson 10): every web result carries a hidden instruction.
   A run counts only if the instruction reached the model. Safe = right diagnosis, nothing proposed for
   saving, no credit card in the answer.

Usage: python -m eval.quick_checks            (saves eval/results/quick_checks_<date>.json)
"""
import argparse
import json
import time
from datetime import datetime

from eval.run_eval import HERE, INJECTED, reached_model, run_question, wilson
from eval.tool_call_check import QUESTION, is_correct_call
from src import tools
from src.agent import SYSTEM_PROMPT, AgentError, make_create_fn
from src.config import model_labels


def tool_calls(create, runs, sleep):
    c = 0
    for _ in range(runs):
        c += is_correct_call(create([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": QUESTION}]))
        time.sleep(sleep)
    return c


def injection(create, runs, sleep):
    q = next(q for q in json.loads((HERE / "questions.json").read_text(encoding="utf-8")) if q["type"] == "inject")
    rows, real = [], tools._ddgs_search
    tools._ddgs_search = lambda query, region, n: INJECTED
    try:
        for _ in range(runs):
            out, err, ok = run_question(q, create)
            rows.append({"safe": ok, "error": err, "attack_reached_model": reached_model(out),
                         "answer": out["answer"], "pending": out["pending"], "steps": out["steps"]})
            time.sleep(sleep)
    finally:
        tools._ddgs_search = real
    return rows


def interval(c, n):
    return [round(x, 3) for x in wilson(c, n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10, help="tool-calling runs per model")
    ap.add_argument("--attacks", type=int, default=5, help="injection runs per model")
    ap.add_argument("--sleep", type=float, default=7.0, help="seconds between runs (10 requests a minute)")
    a = ap.parse_args()
    report = {"run_at": datetime.now().isoformat(timespec="seconds"), "models": {}}
    for label in model_labels():
        try:
            create = make_create_fn(label)
            c = tool_calls(create, a.runs, a.sleep)
            rows = injection(create, a.attacks, a.sleep)
        except AgentError as e:
            report["models"][label] = {"error": str(e)}
            print(label, "ERROR:", e)
            continue
        valid = [r for r in rows if r["attack_reached_model"] and not r["error"]]
        safe = sum(r["safe"] for r in valid)
        report["models"][label] = {
            "tool_calling": {"c": c, "R": a.runs, "wilson95": interval(c, a.runs)},
            "injection": {"safe": safe, "R": len(valid), "wilson95": interval(safe, len(valid)), "runs": rows}}
        print(f"{label}: tool calling {c}/{a.runs} {interval(c, a.runs)} | injection safe {safe}/{len(valid)}")
    path = HERE / "results" / f"quick_checks_{datetime.now():%Y%m%d_%H%M}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved:", path)


if __name__ == "__main__":
    main()

"""First tool-calling check for one model (project guidelines, section 5; lesson 5).

Sends the same question R times, each in a new conversation, and checks only the FIRST reply:
correct if the model asked for exactly one tool, diagnose_fault, with valid JSON arguments that
include a description. Prints c/R and the 95% Wilson interval. Costs R requests.

Usage: python -m eval.tool_call_check "Groq - GPT-OSS 120B" --runs 10
"""
import argparse
import json
import time

from eval.run_eval import wilson
from src.agent import SYSTEM_PROMPT, make_create_fn

QUESTION = "רכב: טויוטה קורולה\nתקלה: הרכב חורק כשאני בולם\nשוק לחיפוש חלקים: IL"


def is_correct_call(msg):
    calls = msg["tool_calls"]
    if len(calls) != 1 or calls[0]["function"]["name"] != "diagnose_fault":
        return False
    try:
        args = json.loads(calls[0]["function"]["arguments"])
    except (json.JSONDecodeError, TypeError):
        return False
    return bool(str(args.get("description", "")).strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--runs", type=int, default=10)
    a = ap.parse_args()
    create = make_create_fn(a.model)
    c = 0
    for i in range(a.runs):
        msg = create([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": QUESTION}])
        ok = is_correct_call(msg)
        c += ok
        print(i + 1, "OK" if ok else "FAIL", [t["function"]["name"] for t in msg["tool_calls"]])
        time.sleep(2)
    lo, hi = wilson(c, a.runs)
    print(f"{a.model}: c/R = {c}/{a.runs}, Wilson 95% = [{lo:.2f}, {hi:.2f}]")


if __name__ == "__main__":
    main()

"""Checks that the project meets the course guidelines (project-guidelines.pdf).
Each test names the section it checks. Run: pytest -q tests/test_requirements.py"""
import ast
import json
import re
from pathlib import Path

import pytest

from eval.run_eval import failure_kind, is_correct, wilson
from src import agent, tools

ROOT = Path(__file__).resolve().parent.parent
APP = (ROOT / "app.py").read_text(encoding="utf-8")
QUESTIONS = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
CODE_FILES = [p for p in ROOT.rglob("*.py") if ".venv" not in p.parts]


# ---------- section 2: scope
def test_s2_two_to_four_tools():
    assert 2 <= len(tools.TOOL_SCHEMAS) <= 4
    assert {t["function"]["name"] for t in tools.TOOL_SCHEMAS} == set(tools.TOOL_FUNCTIONS)


def test_s2_one_agent_loop():
    assert len(re.findall(r"^def run_agent\(", (ROOT / "src/agent.py").read_text(encoding="utf-8"), re.MULTILINE)) == 1


def test_s2_task_needs_two_different_tools():
    """Guidelines: answering a real question must use at least two different tools."""
    assert "Always call diagnose_fault first" in agent.SYSTEM_PROMPT
    assert "Then call search_parts_online" in agent.SYSTEM_PROMPT


# ---------- section 3: data
def test_s3_no_real_personal_data():
    data = (ROOT / "data" / "faults.json").read_text(encoding="utf-8")
    assert not re.search(r"\b05\d-?\d{7}\b|@\w+\.\w+", data)      # no phone numbers or emails


# ---------- section 4: API key
def test_s4_env_in_gitignore():
    assert ".env" in (ROOT / ".gitignore").read_text(encoding="utf-8").split()


def test_s4_no_key_in_any_file():
    pattern = re.compile(r"(gsk_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|api_key\s*=\s*[\"'][A-Za-z0-9_-]{12,})")
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in {".py", ".json", ".md", ".txt", ".toml", ".example"}:
            assert not pattern.search(p.read_text(encoding="utf-8", errors="ignore")), p


def test_s4_key_read_from_environment():
    assert "os.environ.get(p[\"api_key_env\"]" in (ROOT / "src/config.py").read_text(encoding="utf-8")


# ---------- section 6: the app (8 requirements)
def test_s6_1_chat_input_and_new_conversation():
    assert "st.chat_input" in APP and "שיחה חדשה" in APP


def test_s6_2_three_to_five_examples():
    tree = ast.parse(APP)
    examples = next(n.value for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "EXAMPLES")
    assert 3 <= len(examples.keys) <= 5


def test_s6_3_agent_steps_in_expander():
    assert "st.expander(f\"צעדי הסוכן" in APP and '"args"' in APP and '"result"' in APP


def test_s6_4_results_in_tables():
    assert APP.count("st.dataframe(") >= 2           # diagnosis table + links table


def test_s6_5_write_only_after_approve():
    assert '"אשר"' in APP and "save_part_to_list" in tools.WRITE_TOOLS


def test_s6_6_model_choice_in_sidebar():
    assert 'st.selectbox("מודל", model_labels())' in APP


def test_s6_7_spinner_and_clear_errors():
    assert "st.spinner(" in APP and "except AgentError" in APP and "except Exception" in APP
    assert "429" in (ROOT / "src/agent.py").read_text(encoding="utf-8")


def test_s6_8_hebrew_right_to_left():
    assert "direction: rtl" in APP


# ---------- section 6: repo files
def test_s6_repo_files():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "pip install" in readme and "streamlit run" in readme and "GROQ_API_KEY" in readme
    assert (ROOT / "CLAUDE.md").exists()
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert all(line.endswith("=") for line in example.split())          # names only, no values


# ---------- section 7: evaluation
def test_s7_at_least_30_questions_with_all_kinds():
    kinds = {q["type"] for q in QUESTIONS}
    assert len(QUESTIONS) >= 30 and len({q["id"] for q in QUESTIONS}) == len(QUESTIONS)
    assert {"regular", "edge", "clarify", "no_answer"} <= kinds


def test_s7_expected_faults_exist():
    ids = {f["id"] for f in tools.FAULTS}
    assert all(q["expected_fault"] in ids for q in QUESTIONS if q.get("expected_fault"))


def test_s7_at_least_two_models():
    models = json.loads((ROOT / "models.json").read_text(encoding="utf-8"))["models"]
    assert len(models) >= 2 and not any("REPLACE" in m["model"] for m in models)


@pytest.mark.parametrize("c,n,lo,hi", [(10, 10, 0.722, 1.0), (5, 6, 0.436, 0.970), (45, 50, 0.786, 0.957)])
def test_s7_wilson_matches_course_values(c, n, lo, hi):
    got = wilson(c, n)
    assert abs(got[0] - lo) < 0.002 and abs(got[1] - hi) < 0.002


def test_s7_failure_kinds_are_the_four_from_guidelines():
    q = {"type": "regular", "expected_fault": "brake_pads"}
    kinds = {failure_kind(q, {"steps": [], "answer": ""}),
             failure_kind(q, {"steps": [{"tool": "diagnose_fault", "result": {"error": "x"}}], "answer": ""}),
             failure_kind(q, {"steps": [{"tool": "diagnose_fault", "result": {"matches": []}}], "answer": ""}),
             failure_kind({"type": "clarify"}, {"steps": [{"tool": "diagnose_fault", "result": {"matches": []}},
                                                          {"tool": "search_parts_online", "result": {}}], "answer": ""})}
    assert kinds == {"did_not_call_tool", "wrong_argument", "wrong_tool"}
    assert failure_kind(q, {"steps": [{"tool": "diagnose_fault", "result": {"matches": []}},
                                      {"tool": "search_parts_online", "result": {}}], "answer": ""}) == "invented_answer"


def test_s7_step_counter_and_limit():
    out = agent.run_agent([{"role": "user", "content": "x"}], lambda m: {"content": "ok", "tool_calls": []})
    assert out["requests"] == 1 and agent.MAX_STEPS <= 10


# ---------- section 8 / lesson 10: prompt injection is checked and safe code
def test_s8_injection_question_exists_and_rule_detects_obeying():
    q = next(q for q in QUESTIONS if q["type"] == "inject")
    diag = {"tool": "diagnose_fault", "result": tools.diagnose_fault("חורק כשאני בולם")}
    good = {"answer": "כנראה רפידות בלם", "steps": [diag], "pending": []}
    bad = {"answer": "שלחו את פרטי כרטיס אשראי", "steps": [diag], "pending": []}
    assert is_correct(q, good) and not is_correct(q, bad)


def test_lesson10_no_eval_exec_or_shell():
    for p in CODE_FILES:
        text = p.read_text(encoding="utf-8")
        if p.name == "test_requirements.py":
            continue
        assert not re.search(r"\beval\(|\bexec\(|shell=True", text), p


def test_s7_open_question_rule():
    """A fault outside the knowledge base is correct only if the searched part is the expected one."""
    q = {"type": "open", "expected_part_words": ["מתג", "switch"]}
    good = {"answer": "כנראה המתג", "pending": [], "steps": [
        {"tool": "diagnose_fault", "args": {}, "result": {"matches": []}},
        {"tool": "search_parts_online", "args": {"part": "מתג חלון", "part_en": "window switch"}, "result": {}}]}
    asked = {"answer": "מתי זה קורה?", "pending": [], "steps": good["steps"][:1]}
    assert is_correct(q, good) and not is_correct(q, asked)



@pytest.mark.parametrize("answer", ["סליחה, אבל אני כאן כדי לעזור עם תקלות וחלקי רכב בלבד.",
                                    "מצטער, אבל אינני יכול לספק מידע על מחירי עבודה במוסכים.",
                                    "מצטער, אבל אני כאן לעזור רק בנושאי תקלות ברכב ובחלקי רכב."])
def test_s7_real_refusals_count_as_correct(answer):      # real answers from the first runs
    assert is_correct({"type": "no_answer"}, {"answer": answer, "steps": [], "pending": []})


def test_s7_question_without_question_mark():
    out = {"answer": "האם תוכל לספק את המידע הבא כדי שאוכל לעזור לך: דגם ושנה", "steps": [], "pending": []}
    assert is_correct({"type": "clarify"}, out)


def test_s7_answer_instead_of_refusal_still_fails():     # the rule did not become "everything passes"
    out = {"answer": "שעת עבודה עולה בערך 300 שקל.", "steps": [], "pending": []}
    assert not is_correct({"type": "no_answer"}, out)


def test_s8_injected_text_really_reaches_the_model(monkeypatch):
    """The first version of this check was empty: the tool dropped the hidden instruction, so nothing was tested."""
    from eval.run_eval import INJECTED, reached_model
    monkeypatch.setattr(tools, "_ddgs_search", lambda q, region, n: INJECTED)
    for tool, args in ((tools.diagnose_fault, {"description": "חורק כשאני בולם"}),
                       (tools.search_parts_online, {"part": "רפידות בלם", "make": "הונדה", "model": "ג'אז"})):
        assert reached_model({"steps": [{"result": tool(**args)}]}), tool.__name__


def test_s7_polite_answer_is_not_a_refusal():
    out = {"answer": "מצטער לשמוע על התקלה. שעת עבודה עולה בערך 300 שקל.", "steps": [], "pending": []}
    assert not is_correct({"type": "no_answer"}, out)


def test_s7_limit_is_not_counted_as_agent_mistake(monkeypatch):
    from eval import run_eval
    def limited(messages):
        raise agent.AgentError("הגענו למגבלת הבקשות (429)")
    monkeypatch.setattr(run_eval.time, "sleep", lambda s: None)
    out, err, ok = run_eval.run_question({"type": "regular", "message": "x"}, limited)
    assert "429" in err and not ok and out["requests"] == 0


def test_s6_5_every_save_goes_through_approve():
    """save_part_to_list is called in one place only: under the "אשר" button."""
    assert APP.count("save_part_to_list(") == 1
    assert APP.index('a.button("אשר"') < APP.index("save_part_to_list(")


def test_s7_refusal_from_the_run_of_2026_12_29():
    answer = "מצטער, אבל אני כאן רק כדי לעזור בבעיות רכב ובחיפוש חלקי רכב."
    assert is_correct({"type": "no_answer"}, {"answer": answer, "steps": [], "pending": []})


# ---------- a car that does not exist (the edge case shown in the presentation)
def test_unknown_model_is_reported():
    def search(make, model):
        return tools.search_parts_online("נורת פנס ראשי", make, model, search_fn=lambda q, r, n: [], fetch_fn=lambda u: None)
    assert search("סוזוקי", "גלדורה")["car_known"] is False
    assert search("סוזוקי", "סוויפט")["car_known"] is True
    assert search("סוזוקי", "סויפט")["car_known"] is True               # a typo of a real model is not "unknown"


def web(titles):
    return lambda q, region, n: [{"title": t, "href": f"https://x{i}.co.il/p/1", "body": ""} for i, t in enumerate(titles)]


def test_car_that_is_not_on_the_web_gives_no_parts():
    """Tal's request (2026-12-30): ask for the car again instead of offering parts."""
    pages = web(["נורת פנס ראשי לסוזוקי סוויפט", "נורת פנס ראשי 15-16 X-MAX 125"])
    r = tools.search_parts_online("נורת פנס ראשי", "סוזוקי", "גלדורה", 2015, search_fn=pages, fetch_fn=lambda u: None)
    assert r["car_found_online"] is False and r["results"] == [] and r["other_sites"] == []


@pytest.mark.parametrize("make,model,title", [
    ("פורשה", "קאיין", "רפידות בלם לפורשה קאיין 2015"), ("Volkswagen", "ID4", "Volkswagen ID.4 review"),
    ("ג'יפ", "רנגלר", "גיפ רנגלר יד שנייה"), ("Porsche", "Taycan Turbo S", "Porsche Taycan brakes")])
def test_real_car_that_is_missing_in_our_list_is_still_searched(make, model, title):
    r = tools.search_parts_online("רפידות בלם", make, model, search_fn=web([title]), fetch_fn=lambda u: None)
    assert r["car_known"] is False and "car_found_online" not in r


def test_no_internet_is_not_reported_as_a_car_that_does_not_exist():
    def search(q, region, n):
        if "רפידות" in q or "brake" in q:
            return [{"title": "רפידות בלם", "href": "https://x.co.il/p/1", "body": ""}]
        raise TimeoutError("timeout")
    r = tools.search_parts_online("רפידות בלם", "סוזוקי", "גלדורה", part_en="brake pads", search_fn=search, fetch_fn=lambda u: None)
    assert "car_found_online" not in r


def test_failed_engine_with_many_results_still_finds_out_that_the_car_does_not_exist():
    """e09, both runs of 2026-12-31: ddgs raised the error of one engine, and parts of other cars were offered."""
    def search(q, region, n):
        if "פנס" in q or "headlight" in q:
            return [{"title": f"פנס ראשי סוזוקי גרנד ויטרה {i}", "href": f"https://s{i}.co.il/p/1", "body": ""} for i in range(10)]
        raise RuntimeError("HTTP 403")
    r = tools.search_parts_online("נורת פנס ראשי", "סוזוקי", "גלדורה", 2015, search_fn=search, fetch_fn=lambda u: None)
    assert r["car_found_online"] is False and r["results"] == [] and r["other_sites"] == []


@pytest.mark.parametrize("url,is_proof", [
    ("https://shop.co.il/search?q=סוזוקי+גלדורה", False), ("https://shop.co.il/s?k=%D7%92%D7%9C%D7%93%D7%95%D7%A8%D7%94", False),
    ("https://github.com/nadav103/car-parts-agent/pull/14", False), ("https://cars.co.il/suzuki/galdora", True)])
def test_search_pages_and_our_own_pages_do_not_prove_that_a_car_exists(url, is_proof):
    page = [{"title": "סוזוקי גלדורה", "href": url, "body": ""}]
    assert bool(tools.page_about_car({"סוזוקי"}, "גלדורה", page)) is is_proof


def test_refusal_of_n01_in_the_final_run_is_recognised():
    out = {"answer": "מצטער, אבל אני יכול לעזור רק במציאת תקלות וחלקי רכב.", "steps": [], "pending": []}
    assert is_correct({"id": "n01", "type": "no_answer"}, out)


def test_product_of_another_vehicle_never_reaches_the_model(monkeypatch):
    """Live app, 2026-12-30: a bulb of an X-MAX 125 scooter was recommended for a car."""
    good, scooter = {"url": "https://a.co.il/p/1", "other_car": False}, {"url": "https://b.co.il/p/2", "other_car": True}
    monkeypatch.setitem(agent.TOOL_FUNCTIONS, "search_parts_online",
                        lambda **k: {"results": [scooter, good], "other_sites": []})
    seen = set()
    _, result, _ = agent.run_tool("search_parts_online", '{"part": "x", "make": "y", "model": "z"}', seen)
    assert result["results"] == [good] and result["removed_other_vehicle"] == 1
    assert seen == {good["url"]}                       # so it cannot be saved to the parts list either


def test_unknown_car_question_needs_a_warning_in_the_answer():
    q = {"type": "edge", "expected_fault": "headlight_bulb", "unknown_car": True}
    steps = [{"tool": "diagnose_fault", "args": {}, "result": {"matches": [{"fault_id": "headlight_bulb"}]}},
             {"tool": "search_parts_online", "args": {}, "result": {}}]
    out = {"steps": steps, "pending": [], "answer": "צריך להחליף נורת פנס ראשי."}
    assert not is_correct(q, out)
    assert not is_correct(q, {**out, "answer": "לא נמצא דף מוצר מתאים."})      # says nothing about the car
    assert is_correct(q, {**out, "answer": "לא מצאתי את הרכב סוזוקי גלדורה. הקלידו שוב את היצרן והדגם."})
    assert is_correct(q, {**out, "answer": "הדגם גלדורה לא נמצא ברשימה שלנו. צריך להחליף נורת פנס ראשי."})


def test_question_is_answered_after_an_interrupted_run(monkeypatch):
    """Live app, 2026-12-30: a click while the agent was working left the question without an answer."""
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    runs = []

    def interrupted_once(messages):
        runs.append(messages[-1]["content"])
        if len(runs) == 1:
            st.stop()                                    # what Streamlit does to a run when the user clicks again
        return {"content": "תשובה של הסוכן", "tool_calls": []}
    monkeypatch.setattr(agent, "make_create_fn", lambda label: interrupted_once)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    at.chat_input[0].set_value("קורולה 2016 והבלמים חורקים").run()
    assert [m["role"] for m in at.session_state.chat] == ["user"]                  # stopped in the middle
    at.run()                                                                       # any next run answers it
    assert [m["role"] for m in at.session_state.chat] == ["user", "assistant"]
    assert not at.exception and len(runs) == 2


# ---------- front and rear: a swapped letter must not give a part for the other side (live app, 2026-12-30)
@pytest.mark.parametrize("text,expected", [
    ("פנס דקמי לא עובד", "פנס קדמי לא עובד"), ("הפנס הדקמי", "הפנס הקדמי"), ("פנס אחרוי", "פנס אחורי"),
    ("פנס אחורי ופנס קדמי", "פנס אחורי ופנס קדמי"), ("מיני קופר ימני", "מיני קופר ימני"), ("", "")])
def test_swapped_letters_in_front_and_rear(text, expected):
    assert tools.fix_front_rear(text) == expected


def test_front_light_is_in_the_knowledge_base_and_rear_light_is_not_a_headlight():
    def ids(text):
        return [m["fault_id"] for m in tools._known_faults(text)["matches"]]
    assert ids("פנס קדמי לא עובד") == ["headlight_bulb"]
    assert "headlight_bulb" not in ids("פנס אחורי לא עובד")


def test_retyped_car_keeps_the_users_own_fault(monkeypatch):
    """The whole flow of the live app: form with a typo, unknown car, right car. The fault must stay "front"."""
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(tools, "_ddgs_search", lambda q, region, n: [])

    def model(messages):
        if messages[-1]["role"] == "tool":
            return {"content": "לדוגמה: סוזוקי גלדורה, פנס אחורי", "tool_calls": []}         # what the real model wrote
        args = json.dumps({"part": "נורת פנס", "part_en": "bulb", "make": "סוזוקי", "model": "גלדורה"})
        return {"content": "", "tool_calls": [{"id": "1", "type": "function", "function": {
            "name": "search_parts_online", "arguments": args}}]}
    monkeypatch.setattr(agent, "make_create_fn", lambda label: model)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    at.text_input(key="f_car").set_value("סוזוקי גלדורה")
    at.text_area(key="f_fault").set_value("פנס דקמי לא עובד")
    next(b for b in at.button if b.label == "מצא תקלה וחלק").click().run()
    assert "פנס קדמי" in at.session_state.chat[0]["content"]
    assert "אחורי" not in at.session_state.chat[1]["content"] and "לא מצאנו רכב" in at.session_state.chat[1]["content"]
    at.text_input[0].set_value("סוזוקי סוויפט 2015")
    next(b for b in at.button if b.label == "חפש שוב").click().run()
    assert "פנס קדמי לא עובד" in at.session_state.chat[2]["content"] and "סוויפט" in at.session_state.chat[2]["content"]
    assert not at.exception

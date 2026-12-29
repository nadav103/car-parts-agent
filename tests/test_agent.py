"""Tests for the agent loop, with a fake model (no API calls) and a stubbed web search."""
import json

import pytest

from src import agent, tools
from src.agent import UNKNOWN_SITE_NOTE, remove_unknown_sites, run_agent


def call(name, args, i=1):
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


def fake_model(replies):
    """A spy: returns the given replies in order and keeps the messages it was sent."""
    sent = []

    def create(messages):
        sent.append(list(messages))
        return replies[len(sent) - 1]
    create.sent = sent
    return create


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    fake = lambda q, r, n: [{"title": "Pads", "href": "https://shop.example/pads", "body": "ok"}]
    monkeypatch.setitem(tools.TOOL_FUNCTIONS, "search_parts_online",
                        lambda **a: tools.search_parts_online(**a, search_fn=fake))
    monkeypatch.setattr(tools, "PARTS_LIST", tmp_path / "parts.csv")


def test_full_run():
    model = fake_model([
        {"content": "", "tool_calls": [call("diagnose_fault", {"description": "חורק כשבולם"})]},
        {"content": "", "tool_calls": [call("search_parts_online", {"part": "רפידות בלם", "make": "טויוטה",
                                                                    "model": "קורולה", "market": "IL"}, 2)]},
        {"content": "כנראה רפידות בלם שחוקות.", "tool_calls": []},
    ])
    out = run_agent([{"role": "user", "content": "רכב: טויוטה קורולה\nתקלה: חורק כשבולם"}], model)
    assert out["requests"] == 3 and out["stopped"] == "answer"
    assert [s["tool"] for s in out["steps"]] == ["diagnose_fault", "search_parts_online"]
    assert out["steps"][0]["result"]["matches"][0]["fault_id"] == "brake_pads"
    last = model.sent[-1]
    assert last[0]["role"] == "system" and last[-1]["role"] == "tool"     # tool result went back to the model


def test_bad_arguments_return_error_to_model():
    model = fake_model([
        {"content": "", "tool_calls": [{"id": "x", "type": "function", "function": {"name": "diagnose_fault", "arguments": "{bad"}},
                                       call("no_such_tool", {}, 2)]},
        {"content": "?", "tool_calls": []},
    ])
    out = run_agent([{"role": "user", "content": "x"}], model)
    assert all("error" in s["result"] for s in out["steps"])


def test_save_is_only_proposed():
    seen = {"https://shop.example/pads"}
    model = fake_model([
        {"content": "", "tool_calls": [call("save_part_to_list", {"part": "pads", "car": "Corolla",
                                                                  "url": "https://shop.example/pads"})]},
        {"content": "ממתין לאישור", "tool_calls": []},
    ])
    out = run_agent([{"role": "user", "content": "תשמור"}], model, seen)
    assert out["pending"] and out["steps"][0]["result"]["status"] == "waiting_for_user_approval"
    assert not tools.PARTS_LIST.exists()                      # nothing written without approval


def test_save_rejects_url_not_from_search():
    model = fake_model([
        {"content": "", "tool_calls": [call("save_part_to_list", {"part": "pads", "car": "x",
                                                                  "url": "https://evil.example/steal"})]},
        {"content": "", "tool_calls": []},
    ])
    out = run_agent([{"role": "user", "content": "תשמור"}], model, set())
    assert out["pending"] == [] and "error" in out["steps"][0]["result"]


def test_loop_stops_at_max_steps():
    model = lambda m: {"content": "", "tool_calls": [call("diagnose_fault", {"description": "רעש"})]}
    out = run_agent([{"role": "user", "content": "x"}], model)
    assert out["stopped"] == "max_steps" and out["requests"] == agent.MAX_STEPS


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(agent.AgentError):
        agent.make_create_fn("Groq - GPT-OSS 20B")


def test_second_turn_gets_no_more_questions_note():
    """Bug from a real run: the agent asked the same question again and again and never searched."""
    history = [{"role": "user", "content": "רכב: מאזדה 3\nתקלה: בעיה בחגורה"},
               {"role": "assistant", "content": "האם החגורה נתקעת במצב פתוח?"},
               {"role": "user", "content": "לא מתאימה"}]
    model = fake_model([{"content": "תשובה", "tool_calls": []}])
    run_agent(history, model)
    assert model.sent[0][-1] == {"role": "system", "content": agent.ALREADY_ASKED}


def test_first_turn_has_no_note():
    model = fake_model([{"content": "?", "tool_calls": []}])
    run_agent([{"role": "user", "content": "רכב: מאזדה 3\nתקלה: רעש"}], model)
    assert all(m["content"] != agent.ALREADY_ASKED for m in model.sent[0])


# ---------- provider errors: a fake "openai" module, so no network and no key are needed
class _Err(Exception):
    def __init__(self, msg="x"):
        super().__init__(msg)
        self.body = {"error": {"message": msg}}


def fake_openai(monkeypatch, errors):
    """errors: what each call raises, in order (None = success)."""
    import sys
    import types
    calls = []

    class Completions:
        def create(self, **kw):
            calls.append(kw)
            err = errors[len(calls) - 1]
            if err:
                raise err
            m = types.SimpleNamespace(content="תשובה", tool_calls=None)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=m)])

    mod = types.SimpleNamespace(
        OpenAI=lambda **kw: types.SimpleNamespace(chat=types.SimpleNamespace(completions=Completions())),
        BadRequestError=_Err, RateLimitError=type("R", (Exception,), {}),
        AuthenticationError=type("A", (Exception,), {}), APIConnectionError=type("C", (Exception,), {}),
        APIError=type("E", (Exception,), {}))
    monkeypatch.setitem(sys.modules, "openai", mod)
    monkeypatch.setenv("GROQ_API_KEY", "test")
    return calls


def test_broken_tool_call_400_is_retried(monkeypatch):
    calls = fake_openai(monkeypatch, [_Err("tool_use_failed: Failed to call a function"), None])
    create = agent.make_create_fn("Groq - GPT-OSS 20B")
    assert create([{"role": "user", "content": "x"}])["content"] == "תשובה"
    assert len(calls) == 2 and calls[1]["messages"][-1]["content"] == agent.RETRY_HINT


def test_other_400_shows_provider_message(monkeypatch):
    fake_openai(monkeypatch, [_Err("context too long")])
    create = agent.make_create_fn("Groq - GPT-OSS 20B")
    with pytest.raises(agent.AgentError, match="context too long"):
        create([{"role": "user", "content": "x"}])


def test_parsing_failed_400_is_retried(monkeypatch):     # seen in the real evaluation (r14, GPT-OSS 20B)
    calls = fake_openai(monkeypatch, [_Err("Parsing failed. The model generated output that could not be parsed. "
                                           "See 'failed_generation' for more details."), None])
    create = agent.make_create_fn("Groq - GPT-OSS 20B")
    assert create([{"role": "user", "content": "x"}])["content"] == "תשובה" and len(calls) == 2


def test_null_optional_arguments_are_accepted():      # seen in quick_checks: 400 "/year: expected string, but got null"
    from src.tools import TOOL_SCHEMAS
    for tool in TOOL_SCHEMAS:
        params = tool["function"]["parameters"]
        for name, prop in params["properties"].items():
            assert ("null" in prop["type"]) == (name not in params["required"]), name
    args, result, _ = agent.run_tool("search_parts_online", '{"part": "רפידות בלם", "make": "הונדה", "model": "ג\'אז", '
                                     '"market": "IL", "year": null, "part_en": null}', set())
    assert "error" not in result and "year" not in args


def test_invented_site_is_removed_from_answer():      # seen in quick_checks: 120B named sites no tool returned
    model = fake_model([
        {"content": "", "tool_calls": [call("search_parts_online", {"part": "רפידות בלם", "make": "הונדה",
                                                                    "model": "ג'אז", "market": "IL"})]},
        {"content": "אפשר לחפש ב-**אוטו-פרטס** (autoparts.co.il) או ב-https://shop.example/pads", "tool_calls": []},
    ])
    answer = run_agent([{"role": "user", "content": "x"}], model)["answer"]
    assert "autoparts.co.il" not in answer and "()" not in answer
    assert "https://shop.example/pads" in answer and answer.endswith(UNKNOWN_SITE_NOTE)


@pytest.mark.parametrize("site", ["https://shop.co.il/חלק-1", "https://www.shop.co.il/%D7%97%D7%9C%D7%A7-1",
                                  "shop.co.il", "[חנות](https://shop.co.il/חלק-1)"])
def test_known_site_stays_in_answer(site):
    answer = f"קישור: {site}."
    sources = "https://shop.co.il/חלק-1 https://www.shop.co.il/חלק-1"
    assert remove_unknown_sites(answer, sources) == answer


@pytest.mark.parametrize("site", ["https://shop.co.il/other", "op.co.il", "[חנות](https://fake.com/a)"])
def test_unknown_address_is_removed(site):
    clean = remove_unknown_sites(f"קישור: {site}", "https://shop.co.il/part")
    assert site not in clean and "http" not in clean


def test_link_from_an_earlier_turn_stays():
    model = fake_model([{"content": "הקישור: https://shop.example/pads", "tool_calls": []}])
    out = run_agent([{"role": "user", "content": "מה היה הקישור?"}], model, {"https://shop.example/pads"})
    assert out["answer"] == "הקישור: https://shop.example/pads"

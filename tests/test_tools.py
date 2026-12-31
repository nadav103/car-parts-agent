"""Tests for the tools. Expected values come from the knowledge base spec, not from running the code.
Categories: regular, boundary, empty/missing, invalid, business rule."""
import pytest

from src import tools
from src.tools import car_label, decode_vin, diagnose_fault, normalize_car, save_part_to_list, search_parts_online


def top(result):
    return result["matches"][0]["fault_id"]


# ---------- diagnose_fault
def test_regular_brakes_hebrew():
    assert top(diagnose_fault("הרכב חורק כשאני בולם")) == "brake_pads"


def test_regular_english():
    assert top(diagnose_fault("squeal when braking")) == "brake_pads"


def test_regular_dtc_only():
    assert top(diagnose_fault("", dtc_code="P0420")) == "catalytic"


def test_dtc_lowercase_is_accepted():                      # boundary: code written in lower case
    assert top(diagnose_fault("", dtc_code="p0301")) == "ignition_coil"


def test_hebrew_prefix_is_matched():                        # boundary: "בבלימה" contains the stem "בלימ"
    assert top(diagnose_fault("רעידות בהגה בבלימה")) == "brake_discs"


def test_hebrew_final_letter_is_matched():                 # boundary: "בולם" (final mem) vs "בולמת"
    assert top(diagnose_fault("היא חורקת כשאני בולמת")) == "brake_pads"


def test_empty_input_is_error():                            # empty
    assert "error" in diagnose_fault("", dtc_code="")


def test_no_match_asks_for_details():                       # empty result
    r = diagnose_fault("המכונית עושה בעיות")
    assert r["matches"] == [] and "note" in r


def test_invalid_dtc():                                     # invalid
    assert "error" in diagnose_fault("רעש", dtc_code="P99")


def test_diesel_only_fault_is_skipped_for_petrol():         # business rule
    assert diagnose_fault("קשה להתניע בבוקר כשקר", fuel="petrol")["matches"] == []
    assert top(diagnose_fault("קשה להתניע בבוקר כשקר", fuel="diesel")) == "glow_plugs"


def test_brakes_are_safety_critical():                      # business rule
    assert diagnose_fault("הרכב חורק כשאני בולם")["matches"][0]["safety_critical"] is True


def test_at_most_three_matches():
    assert len(diagnose_fault("מנוע רועד מגמגם סרק לא יציב רעידות סרק")["matches"]) <= 3


# ---------- decode_vin (no network needed for these)
@pytest.mark.parametrize("vin", ["", "123", "1HGCM82633A00435O", "1HGCM82633A0043521"])
def test_invalid_vin(vin):
    assert "error" in decode_vin(vin)


def test_vin_service_down(monkeypatch):
    def boom(*a, **k):
        raise ConnectionError
    monkeypatch.setattr(tools.requests, "get", boom)
    assert "error" in decode_vin("1HGCM82633A004352")


# ---------- search_parts_online (with a stub instead of the web)
def stub(results):
    return lambda q, r, n: results


def test_search_regular_us():
    r = search_parts_online("brake pads", "Toyota", "Corolla", 2015, "US", search_fn=stub(
        [{"title": "Brake Pads for Toyota Corolla", "href": "https://www.rockauto.com/a", "body": "x"}]))
    assert r["results"][0]["domain"] == "rockauto.com" and r["results"][0]["match"] == "likely"
    assert "Toyota Corolla 2015 brake pads" in r["queries"]


def test_search_drops_non_http_links():
    r = search_parts_online("pads", "Kia", "Rio", None, "IL",
                            search_fn=stub([{"title": "x", "href": "javascript:alert(1)", "body": ""}]))
    assert r["results"] == []


def test_search_invalid_market():
    assert "error" in search_parts_online("pads", "Kia", "Rio", None, "UK", search_fn=stub([]))


def test_search_missing_car():
    assert "error" in search_parts_online("pads", "", "Rio", None, "IL", search_fn=stub([]))


def test_search_network_error():
    def boom(q, r, n):
        raise TimeoutError
    assert "error" in search_parts_online("pads", "Kia", "Rio", None, "IL", search_fn=boom)


# ---------- save_part_to_list
def test_save_writes_one_row(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "PARTS_LIST", tmp_path / "parts.csv")
    assert save_part_to_list("רפידות בלם", "קורולה 2016", "https://shop.example/a")["saved"]
    assert len((tmp_path / "parts.csv").read_text(encoding="utf-8").splitlines()) == 2   # header + row


def test_save_rejects_bad_url(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "PARTS_LIST", tmp_path / "parts.csv")
    assert "error" in save_part_to_list("x", "y", "not a url")
    assert not (tmp_path / "parts.csv").exists()


# ---------- normalize_car: spelling mistakes in the car name
@pytest.mark.parametrize("text,expected", [
    ("סוזוקי סוויפט", "Suzuki Swift"),            # regular
    ("סוזוקי סןויפט", "Suzuki Swift"),            # typo: ן instead of ו
    ("סוויפן", "Suzuki Swift"),                   # typo and no make: the make is found from the model
    ("טויטה קורלה 2016", "Toyota Corolla 2016"),  # two typos and a year
    ("toyota corola", "Toyota Corolla"),          # English with a typo
    ("ניסן קשקאי", "Nissan Qashqai"),              # second common Hebrew spelling
])
def test_normalize_car(text, expected):
    assert car_label(normalize_car(text), "en") == expected


def test_normalize_car_marks_fix():
    assert normalize_car("סוזוקי סןויפט")["fixed"] is True
    assert normalize_car("סוזוקי סוויפט")["fixed"] is False


def test_normalize_car_unknown_text_is_kept():                  # empty result: nothing invented
    c = normalize_car("מכונית אדומה")
    assert c["make_en"] is None and car_label(c) == "מכונית אדומה"


# ---------- search: ranking and cleaning
def test_search_fixes_car_name_and_searches_both_languages():
    r = search_parts_online("רפידות בלם", "סוזוקי", "סןויפט", 2015, "IL", search_fn=stub([]))
    assert r["car_searched"] == "סוזוקי סוויפט 2015" and r["car_name_fixed"] is True
    assert "רפידות בלם סוזוקי סוויפט" in r["queries"] and "Suzuki Swift brake pads" in r["queries"]


def test_search_drops_non_shops_duplicates_and_finds_prices():
    raw = [{"title": "How to", "href": "https://www.youtube.com/watch?v=1", "body": ""},
           {"title": "Pads Swift", "href": "https://www.ebay.com/itm/2", "body": "US $24.99"},
           {"title": "רפידות סוויפט", "href": "https://shop.co.il/p", "body": "מחיר 189 ₪"},
           {"title": "dup", "href": "https://shop.co.il/p", "body": ""}]
    r = search_parts_online("רפידות בלם", "סוזוקי", "סוויפט", None, "IL", search_fn=stub(raw))
    domains = [x["domain"] for x in r["results"]]
    assert "youtube.com" not in domains and domains.count("shop.co.il") == 1
    assert {x["price"] for x in r["results"]} == {"US $24.99", "189 ₪"}


def test_search_one_query_failing_still_returns_results():
    calls = []

    def flaky(q, region, n):
        calls.append(q)
        if len(calls) == 1:
            raise TimeoutError
        return [{"title": "Pads", "href": "https://shop.example/a", "body": ""}]
    r = search_parts_online("brake pads", "Kia", "Rio", None, "US", search_fn=flaky)
    assert len(r["results"] + r["other_sites"]) == 1


def test_typo_in_long_word_still_diagnosed():                   # boundary: fuzzy match only for long stems
    assert top(diagnose_fault("הרכב קופץ ומתנדנד")) == "shock_absorbers"
    assert diagnose_fault("הרכב רועד")["matches"] == []          # short word: no false match


def test_seat_belt_in_knowledge_base():
    assert top(diagnose_fault("חגורת הבטיחות לא נגללת חזרה")) == "seat_belt"


def test_fault_outside_knowledge_base_uses_web():
    raw = [{"title": "מתג חלון מאזדה 3 לא עובד - פורום", "href": "https://forum.example.co.il/t/1", "body": "החלפתי מתג"},
           {"title": "skip", "href": "https://www.facebook.com/x", "body": ""}]
    r = diagnose_fault("מתג החלון לא עובד", car="מזדה 3", description_en="window switch not working",
                       search_fn=stub(raw))
    assert r["matches"] == [] and "estimate" in r["note"]
    assert [w["domain"] for w in r["web"]] == ["forum.example.co.il"]
    assert "מאזדה 3" in r["web_queries"][0] and "Mazda 3 window switch" in r["web_queries"][1]


def test_diagnosis_still_works_when_web_is_down():
    def down(q, region, n):
        raise TimeoutError
    r = diagnose_fault("הרכב חורק כשאני בולם", search_fn=down)
    assert top(r) == "brake_pads" and "web_error" in r


def test_search_with_part_outside_knowledge_base():
    r = search_parts_online("מגב אחורי", "מאזדה", "3", None, "IL", part_en="rear wiper arm", search_fn=stub([]))
    assert any("rear wiper arm" in q for q in r["queries"])


# ---------- shop search opens the pages and keeps real product pages
PRODUCT_HTML = """<html><head><title>צופר לשברולט מליבו | חנות</title>
<script type="application/ld+json">{"@type": "Product", "offers": {"price": "149", "priceCurrency": "ILS"}}</script>
</head><body><h1>צופר מקורי שברולט מליבו 2016-2020</h1><button>הוסף לסל</button></body></html>"""
CATEGORY_HTML = """<html><head><title>חלקי חילוף לשברולט</title></head>
<body><h1>חלקי חילוף לשברולט</h1>מסננים, רפידות, צופר... הוסף לסל</body></html>"""
RAW = [{"title": "חלקי חילוף לשברולט", "href": "https://cat.co.il/chevrolet", "body": ""},
       {"title": "צופר שברולט", "href": "https://shop.co.il/product/123", "body": ""},
       {"title": "חיפוש", "href": "https://www.bing.com/search?q=x", "body": ""}]
PAGES = {"https://cat.co.il/chevrolet": CATEGORY_HTML, "https://shop.co.il/product/123": PRODUCT_HTML}


def test_product_page_is_exact_and_first():
    r = search_parts_online("צופר", "שברולט", "מליבו", None, "IL", search_fn=stub(RAW), fetch_fn=PAGES.get)
    best = r["results"][0]
    assert best["url"] == "https://shop.co.il/product/123" and best["match"] == "exact"
    assert best["price"] == "149 ILS" and best["checked"] is True


def test_category_page_is_not_a_product():
    r = search_parts_online("צופר", "שברולט", "מליבו", None, "IL", search_fn=stub(RAW), fetch_fn=PAGES.get)
    assert [x["url"] for x in r["other_sites"]] == ["https://cat.co.il/chevrolet"]
    assert all("bing.com" not in x["url"] for x in r["results"] + r["other_sites"])     # no search engines


def test_product_of_other_car_is_only_part_match():
    html = PRODUCT_HTML.replace("שברולט מליבו", "טויוטה קורולה")
    r = search_parts_online("צופר", "שברולט", "מליבו", None, "IL", search_fn=stub(RAW[1:2]), fetch_fn=lambda u: html)
    assert r["results"][0]["match"] == "part"


REAL_FETCH = tools._fetch_page          # saved before the test stub replaces it


@pytest.mark.parametrize("url", ["http://localhost:8501/", "http://127.0.0.1/admin", "file:///etc/passwd",
                                 "http://[::1]/"])
def test_local_addresses_are_never_opened(url):    # security: a web result cannot make us open local pages
    assert REAL_FETCH(url) is None


def test_model_not_in_car_list_is_still_searched():          # bug: "מליבו" was dropped from the queries
    r = search_parts_online("צופר", "שברולט", "מודלX", None, "IL", search_fn=stub([]))
    assert r["queries"][0] == "צופר שברולט מודלX"


# ---------- any car works: a car that is not in our list is kept exactly as typed
@pytest.mark.parametrize("make,model", [("פורשה", "קאיין"), ("לנד רובר", "דיפנדר"), ("BMW", "X5"),
                                        ("ג'יפ", "רנגלר"), ("וולוו", "XC60")])
def test_car_not_in_list_is_searched_as_typed(make, model):     # bug: "פורשה קאיין" became "קיה פורטה"
    r = search_parts_online("צופר", make, model, None, "IL", search_fn=stub([]))
    assert r["car_searched"] == f"{make} {model}" and r["car_name_fixed"] is False
    assert r["queries"][0] == f"צופר {make} {model}"


def test_zero_price_is_not_shown():                    # seen in the demo video: "0 ₪"
    html = PRODUCT_HTML.replace('"price": "149"', '"price": "0.00"')
    r = search_parts_online("צופר", "שברולט", "מליבו", None, "IL", search_fn=stub(RAW[1:2]), fetch_fn=lambda u: html)
    assert r["results"][0]["price"] is None


def test_other_spelling_of_model_is_exact_match():     # seen in the demo video: the shop wrote "מאליבו"
    html = PRODUCT_HTML.replace("שברולט מליבו", "שברולט מאליבו")
    r = search_parts_online("צופר", "שברולט", "מליבו", None, "IL", search_fn=stub(RAW[1:2]), fetch_fn=lambda u: html)
    assert r["results"][0]["match"] == "exact"


@pytest.mark.parametrize("text", ["בלמים חורקים", "הבלמים חורקים כשאני עוצר"])   # the app's own example button
def test_squeaking_brakes_found_in_knowledge_base(text):
    assert top(diagnose_fault(text)) == "brake_pads"


def test_honda_accord_is_known():
    assert car_label(normalize_car("הונדה אקורד"), "en") == "Honda Accord"


def test_whole_part_name_comes_before_similar_part():      # demo video: an oil filter was recommended for "שמן מנוע"
    page = '<script type="application/ld+json">{{"@type": "Product"}}</script><h1>{}</h1>'
    pages = {"https://a.co.il/p/1": page.format("פילטר שמן שברולט מליבו"),
             "https://b.co.il/p/2": page.format("שמן מנוע 5W-30 שברולט מליבו")}
    raw = [{"title": "x", "href": u, "body": ""} for u in pages]
    r = search_parts_online("שמן מנוע", "שברולט", "מליבו", part_en="engine oil", search_fn=stub(raw), fetch_fn=pages.get)
    assert [x["url"] for x in r["results"]] == ["https://b.co.il/p/2", "https://a.co.il/p/1"]


# ---------- the right part, car and year (real titles from the evaluation and the live app, 2026-12-29)
def fits(title, part, make, model, part_en=None, year=None):
    """The match of ONE product page with this title, as search_parts_online returns it."""
    html = f'<script type="application/ld+json">{{"@type": "Product"}}</script><h1>{title}</h1><p>ספורטאז טוסון קורולה 3</p>'
    r = search_parts_online(part, make, model, year, "IL", part_en=part_en, fetch_fn=lambda u: html,
                            search_fn=stub([{"title": title, "href": "https://shop.co.il/product/12345", "body": ""}]))
    return (r["results"] + r["other_sites"])[0]


@pytest.mark.parametrize("title,part,make,model,part_en,expected", [
    ("משאבת בלם מרכזית לטויוטה קורולה 2003-2007", "משאבת בלמים", "טויוטה", "קורולה", None, "exact"),
    ("משאבת מים GMB GWT133 – טויוטה קורולה 2001–2007", "משאבת בלמים", "טויוטה", "קורולה", None, "similar"),
    ("חיישן לחץ אוויר לסיאט איביזה 1600 1998 מקורי", "חיישן זרימת אוויר", "סיאט", "איביזה", "MAF sensor", "similar"),
    ("אלטרנטור מאזדה 3 2.0", "אלטרנטור", "מאזדה", "3", "alternator", "exact"),
    ("סליל הצתה טויוטה אוונסיס מ2003-2014", "סליל הצתה", "מאזדה", "3", "ignition coil", "part"),   # 3 is only in "2003"
    ("רפידות בלם קדמיות לקיה ספורטז' 2013", "רפידות בלם", "מאזדה", "3", "brake pads", "part"),
    ("בולם אח' שברולט ספארק מ10", "בולמי זעזועים", "שברולט", "ספארק", "shock absorbers", "exact"),
    ("מכסה רדיאטור סובארו אימפרזה", "רדיאטור", "סובארו", "אימפרזה", "radiator", "similar"),
    ("Genuine Kia Sportage A/C Compressor", "מדחס מזגן", "קיה", "ספורטאז'", "AC compressor", "exact"),
])
def test_match_checks_whole_part_and_model_in_title(title, part, make, model, part_en, expected):
    assert fits(title, part, make, model, part_en)["match"] == expected


def test_part_of_another_make_is_marked():                    # a Camry converter was first for a Tucson
    r = fits("ממיר קטליטי תואם לטויוטה קאמרי 2012 2013", "ממיר קטליטי", "יונדאי", "טוסון", "catalytic converter")
    assert r["match"] == "part" and r["other_car"] is True
    assert fits("נורת פנס ראשי 15-16 X-MAX 125", "נורת פנס ראשי", "רנו", "קליאו", "headlight bulb")["other_car"] is True


@pytest.mark.parametrize("title,year,expected", [
    ("רפידות בלם טויוטה קורולה מ-2013 עד 2018", 2016, True),
    ("רפידות בלם טויוטה קורולה 2003-2007", 2016, False),
    ("רפידות בלם קורולה 13-18", 2016, True),
    ("רפידות בלם קורולה מ10", 2016, True),                     # boundary: "from 2010" is trusted for 7 years
    ("רפידות בלם קורולה מ10", 2018, False),
    ("רפידות בלם קורולה עד 2015", 2016, False),
    ("2017 Toyota Corolla brake pads", 2011, False),
    ("רפידות בלם טויוטה קורולה", 2016, None),                   # no year in the title
    ("רפידות בלם קורולה 2003-2007", None, None),                # the user gave no year
])
def test_year_of_the_product(title, year, expected):
    r = fits(title, "רפידות בלם", "טויוטה", "קורולה", "brake pads", year)
    assert r["year_fit"] is expected and r["match"] == ("year" if expected is False else "exact")


def test_similar_part_is_last_even_with_a_price():             # live app: a water pump was the recommended button
    page = '<script type="application/ld+json">{{"@type": "Product", "offers": {{"price": "{}"}}}}</script><h1>{}</h1>'
    pages = {"https://a.co.il/p/1": page.format("195", "משאבת מים טויוטה קורולה"),
             "https://b.co.il/p/2": page.format("0", "משאבת בלם מרכזית לטויוטה קורולה")}
    raw = [{"title": "x", "href": u, "body": ""} for u in pages]
    r = search_parts_online("משאבת בלמים", "טויוטה", "קורולה", search_fn=stub(raw), fetch_fn=pages.get)
    assert [x["match"] for x in r["results"]] == ["exact", "similar"] and "בלם" in r["results"][0]["title"]


@pytest.mark.parametrize("url", ["https://www.amazon.com/s?k=civic+axle", "https://www.ebay.com/b/x/33612/bn_1",
                                 "https://shop.co.il/product-category/רפידות/"])
def test_list_pages_are_not_products(url):
    html = '<script type="application/ld+json">{"@type": "Product"}</script><h1>רפידות בלם טויוטה קורולה</h1>'
    r = search_parts_online("רפידות בלם", "טויוטה", "קורולה", fetch_fn=lambda u: html,
                            search_fn=stub([{"title": "רפידות בלם טויוטה קורולה", "href": url, "body": ""}]))
    assert r["results"] == [] and len(r["other_sites"]) == 1


def test_free_shipping_amount_is_not_the_price():
    html = "<h1>רפידות בלם טויוטה קורולה</h1>משלוח חינם מעל 299 ₪ הוסף לסל מחיר 120 ₪"
    r = search_parts_online("רפידות בלם", "טויוטה", "קורולה", fetch_fn=lambda u: html,
                            search_fn=stub([{"title": "x", "href": "https://shop.co.il/p/1", "body": ""}]))
    assert r["results"][0]["price"] == "120 ₪"


# ---------- negation and safety
def test_symptom_after_not_is_not_a_match():
    assert diagnose_fault("הבלמים לא חורקים, אבל הרדיו לא עובד")["matches"] == []
    assert top(diagnose_fault("הבלמים חורקים והרכב לא בולם טוב")) == "brake_pads"       # "not braking" is a fault


def test_safety_flag_also_outside_the_knowledge_base():
    r = diagnose_fault("הבלמים לא עוצרים והדוושה נופלת לרצפה")
    assert r["matches"] == [] and r["safety_critical"] is True
    assert diagnose_fault("המזגן לא מקרר")["safety_critical"] is False


def test_search_engine_ads_are_not_sources():                  # a bing.com ad was a "source" in the evaluation
    raw = [{"title": "ad", "href": "https://www.bing.com/aclick?ld=1", "body": ""}]
    assert diagnose_fault("הרדיו לא עובד", search_fn=stub(raw))["web"] == []


def test_every_user_has_a_separate_list(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    save_part_to_list("רפידות", "קורולה", "https://shop.example/a", path=a)
    assert a.exists() and not b.exists()


@pytest.mark.parametrize("part,part_en,title,expected", [
    ("פנס קדמי", "headlight", "פנס אחורי סוזוקי סוויפט שמאל (2008-2010)", "similar"),      # was "full" until 2026-12-31
    ("פנס אחורי", "tail light", "סוזוקי סוויפט פנס ראשי ימין (מתאים לשנים 2007-2010)", "similar"),
    ("פנס קדמי", "headlight", "סוזוקי סוויפט פנס ראשי ימין (מתאים לשנים 2007-2010)", "full"),
    ("פנס אחורי", "tail light", "פנס אחורי סוויפט 08-10 שמאל", "full"),
    ("פנס קדמי", "headlight", "פנס ערפל קדמי שמאל לסוזוקי סוויפט 2006-2011", "similar"),
    ("רפידות בלם קדמיות", "front brake pads", "רפידות בלם אחוריות סוזוקי סוויפט", "similar"),
    ("רפידות בלם קדמיות", "front brake pads", "רפידות בלם קדמי ואחורי סוזוקי סוויפט", "full"),
    ("רפידות בלם", "brake pads", "רפידות בלם אחוריות סוזוקי סוויפט", "full")])
def test_front_part_is_not_a_rear_part(part, part_en, title, expected):
    assert tools.part_fit((part, part_en), title) == expected


def test_both_names_of_a_headlight_are_searched():
    asked = []
    search_parts_online("פנס קדמי", "סוזוקי", "סוויפט", 2009, "IL", part_en="headlight",
                        search_fn=lambda q, region, n: asked.append(q) or [], fetch_fn=lambda u: None)
    assert any("פנס ראשי" in q for q in asked) and any("פנס קדמי" in q for q in asked)

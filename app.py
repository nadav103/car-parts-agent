"""Streamlit app: find the fault and the right part for your car.   Run: streamlit run app.py"""
import re
from uuid import uuid4

import pandas as pd
import streamlit as st

from src.agent import AgentError, make_create_fn, run_agent
from src.config import model_labels
from src.tools import DATA, car_label, fix_front_rear, is_safety, normalize_car, save_part_to_list

EXAMPLES = {
    "בלמים חורקים": {"car": "טויוטה קורולה", "fault": "הרכב חורק כשאני בולם", "year": "2016"},
    "לא מתניע בבוקר": {"car": "יונדאי i30", "fault": "האוטו לא מתניע, המתנע מסתובב לאט ונשמע קליק", "year": ""},
    "נורת צ'ק אנג'ין": {"car": "מאזדה 3", "fault": "נדלקה נורת מנוע והמנוע רועד", "year": "2014", "dtc": "P0301"},
    "רעש מהגלגל": {"car": "סקודה אוקטביה", "fault": "יש זמזום מהגלגל שמתגבר עם המהירות", "year": ""},
}
FUELS = {"לא ידוע": None, "בנזין": "petrol", "דיזל": "diesel", "היברידי": "petrol", "חשמלי": None}

st.set_page_config(page_title="מוצא חלקי חילוף", page_icon="🔧", layout="wide")
st.markdown("""<style>
.stApp, .stMarkdown, .stChatMessage, .stButton, .stAlert, [data-testid="stSidebar"], .stTextInput, .stTextArea,
.stSelectbox, .stForm {direction: rtl; text-align: right;}
code, pre, [data-testid="stJson"], [data-testid="stDataFrame"] {direction: ltr; text-align: left;}
</style>""", unsafe_allow_html=True)

ss = st.session_state
ss.setdefault("chat", [])         # [{"role", "content", optional "steps", "pending", "decided"}]
ss.setdefault("seen_urls", set())  # links the agent found in this conversation
ss.setdefault("list_id", uuid4().hex)  # every visitor has a separate parts list
PARTS_FILE = DATA / f"my_parts_{ss.list_id}.csv"


def pick_example(name):
    ss.example = name            # handled in the main flow, which sends it to the agent


def example_message(name, market_code):
    ex = EXAMPLES[name]
    lines = [f"רכב: {ex['car']}", f"תקלה: {ex['fault']}", f"שוק לחיפוש חלקים: {market_code}"]
    if ex.get("year"):
        lines.append(f"שנה: {ex['year']}")
    if ex.get("dtc"):
        lines.append(f"קוד שגיאה: {ex['dtc']}")
    return "\n".join(lines)


def new_conversation():
    ss.chat, ss.seen_urls = [], set()


def last_result(steps, tool):
    for s in reversed(steps or []):
        if s["tool"] == tool and "error" not in s["result"]:
            return s["result"]
    return None


WAITING = "הכנתי את החלק לשמירה. כדי לשמור אותו ברשימה, לחצו \"אשר\" למטה."


def show_price(price):
    """'381.00 ILS' -> '381 ₪', '141.81 USD' -> '$141.81'."""
    text = re.sub(r"\.00(?!\d)", "", price or "")
    m = re.fullmatch(r"([\d.,]+)\s*(ILS|USD)", text)
    return text if not m else (f"{m[1]} ₪" if m[2] == "ILS" else f"${m[1]}")


def match_label(r):
    """What the user sees about the fit of one product."""
    if r.get("other_car"):
        return "⚠️ נראה שמיועד לרכב אחר"
    if r["match"] in ("exact", "likely"):
        year = "החלק, הדגם והשנה" if r.get("year_fit") else "החלק והדגם, לוודא שנה"
        return f"✅ {year}" if r["match"] == "exact" else f"🔎 {year} (לפי הכותרת)"
    return {"year": "⚠️ מיועד לשנים אחרות", "part": "⚠️ לוודא התאמה לדגם",
            "similar": "⚠️ חלק דומה, לא החלק שחיפשנו"}.get(r["match"], "")


def car_not_found(steps):
    """The fixed message for a car that is not on the web, or None. It replaces the model's own text, which
    once gave the same wrong car as an example of a correct name."""
    found = last_result(steps, "search_parts_online")
    if not found or found.get("car_found_online") is not False:
        return None
    return (f"לא מצאנו רכב בשם \"{found.get('car_searched', '')}\", גם לא בחיפוש באינטרנט. "
            "אולי יש טעות בשם. כדי להמשיך, הקלידו שוב את היצרן והדגם.")


def retype_car(idx):
    """Ask for the car's name again and go on with the same fault."""
    if idx != len(ss.chat) - 1:            # an old answer: the user already typed again
        return
    with st.form(f"retype_{idx}"):
        car = st.text_input("הקלידו שוב את היצרן והדגם, ונמשיך לחפש את אותה תקלה", placeholder="למשל: סוזוקי סוויפט 2015")
        if st.form_submit_button("חפש שוב", type="primary", width="stretch") and car.strip():
            ss.retype = car.strip()
            st.rerun()


def show_turn(item, idx):
    """Show one answer of the agent: text, diagnosis, links, approvals, steps."""
    text = item["content"]
    proposed = any(s["tool"] == "save_part_to_list" for s in item.get("steps") or [])
    if proposed and item.get("pending") and not item.get("decided") and "נשמר" in text:
        text = WAITING                     # the model said "saved" before the user approved: not true yet
    missing = car_not_found(item.get("steps"))
    if missing:
        st.warning(missing)
    else:
        st.markdown(text)
    diag = last_result(item.get("steps"), "diagnose_fault")
    found = last_result(item.get("steps"), "search_parts_online")
    if (diag and diag.get("safety_critical")) or (found and is_safety(found.get("part_searched"))):
        st.warning("⚠️ תקלה שקשורה לבטיחות. מומלץ שמוסך יבדוק את הרכב לפני שממשיכים לנסוע.")
    if diag and diag.get("matches"):
        st.dataframe(pd.DataFrame([{"תקלה אפשרית": m["fault"], "חלק": m["part"], "התאמה": m["score"],
                                    "לבדוק קודם": m["check_first"]} for m in diag["matches"]]),
                     hide_index=True, width="stretch")
    if diag is not None and not diag.get("matches") and found and not missing:
        st.info("האבחון מבוסס על חיפוש באינטרנט ועל ידע המודל (התקלה לא במאגר התקלות הנפוצות). כדאי לאשר מול מכונאי או מוכר.")
    if diag and diag.get("web"):
        with st.expander(f"מקורות לאבחון מהאינטרנט ({len(diag['web'])})"):
            for w in diag["web"]:
                st.markdown(f"- [{w['title'] or w['domain']}]({w['url']}) · {w['domain']}")
    search_error = next((s["result"]["error"] for s in reversed(item.get("steps") or [])
                         if s["tool"] == "search_parts_online" and "error" in s["result"]), None)
    if missing:
        retype_car(idx)
        found = None                       # nothing to show below: no shops and no parts for this car
    if found and found.get("car_known") is False:
        st.warning(f"הדגם \"{found.get('car_searched', '')}\" לא נמצא ברשימת הדגמים שלנו. כדאי לוודא שהשם נכון. "
                   "חיפשנו לפי מה שכתבתם.")
    if found and (found.get("results") or found.get("other_sites")):
        st.caption(f"חיפשתי {found.get('part_searched', '')} עבור {found.get('car_searched', '')}. "
                   "הסוכן בדק עד 16 דפים: האם הכותרת מזכירה את החלק, את הדגם ואת השנה.")
        products = found.get("results") or []
        if products:
            best = products[0]
            if best["match"] == "exact":            # the big button only when the app checked the page
                st.link_button(f"🛒 לחלק המומלץ: {best['title'][:60]} · {best['domain']}"
                               + (f" · {show_price(best['price'])}" if best.get("price") else ""),
                               best["url"], type="primary", width="stretch")
            elif best["match"] == "likely":         # many Israeli shops block servers abroad, not the user
                st.info("🔎 לפי הכותרת אלה החלק והדגם הנכונים, אבל החנות חסמה את הבדיקה האוטומטית של האפליקציה. "
                        "הקישור בדרך כלל נפתח אצלכם. לפני קנייה כדאי לוודא התאמה מול המוכר.")
            else:
                st.warning("לא נמצא דף שבו הצלחתי לאמת גם את החלק וגם את הדגם. אלה אפשרויות לבדיקה מול המוכר.")
            links = pd.DataFrame([{"מוצר": r["title"], "אתר": r["domain"], "מחיר": show_price(r.get("price")),
                                   "התאמה": match_label(r), "קישור": r["url"]} for r in products])
            st.dataframe(links, hide_index=True, width="stretch",
                         column_config={"קישור": st.column_config.LinkColumn("קישור", display_text="למוצר")})
            c1, c2 = st.columns([4, 1])
            pick = c1.selectbox("שמירה לרשימת החלקים", range(len(products)), key=f"pick_{idx}",
                                format_func=lambda j: products[j]["domain"] + " · " + products[j]["title"][:50])
            if c2.button("שמור", key=f"save_{idx}"):
                item["pending"] = (item.get("pending") or []) + [      # saved only after "אשר" below
                    {"part": found["part_searched"], "car": found["car_searched"], "url": products[pick]["url"], "note": ""}]
                st.rerun()
        else:
            st.warning("לא נמצא דף מוצר של החלק הזה לדגם הזה. אלה חנויות שמוכרות חלקים לרכב, אפשר לחפש אצלן או להתקשר.")
        if found.get("other_sites"):
            with st.expander(f"חנויות נוספות עם דפים כלליים ({len(found['other_sites'])})", expanded=not products):
                for r in found["other_sites"]:
                    st.markdown(f"- [{r['title'] or r['domain']}]({r['url']}) · {r['domain']}")
    elif search_error:
        st.warning("החיפוש באינטרנט נכשל כרגע. נסו שוב בעוד דקה.")
    elif found and found.get("removed_other_vehicle"):
        st.info("נמצאו רק חלקים שמיועדים לרכבים אחרים, ולכן לא הצגנו אותם.")
    elif found is not None:
        st.info("החיפוש לא החזיר תוצאות. נסו לשנות את שוק החיפוש בסרגל הצד.")
    for j, p in enumerate(item.get("pending") or []):
        decided = item.setdefault("decided", {}).get(j)
        with st.container(border=True):
            st.markdown(f"**לשמור ברשימה?** {p['part']} · {p['car']}  \n{p['url']}")
            if decided:
                st.info(decided)
            else:
                a, b = st.columns(2)
                if a.button("אשר", key=f"ok_{idx}_{j}", type="primary", width="stretch"):
                    res = save_part_to_list(**p, path=PARTS_FILE)
                    item["decided"][j] = "נשמר ברשימת החלקים." if res.get("saved") else "השמירה נכשלה."
                    st.rerun()
                if b.button("בטל", key=f"no_{idx}_{j}", width="stretch"):
                    item["decided"][j] = "בוטל. לא נשמר דבר."
                    st.rerun()
    if item.get("steps"):
        with st.expander(f"צעדי הסוכן ({len(item['steps'])} הפעלות כלים, {item.get('requests', '?')} בקשות למודל)"):
            for i, s in enumerate(item["steps"], 1):
                st.markdown(f"**{i}. `{s['tool']}`**")
                st.json({"args": s["args"], "result": s["result"]}, expanded=False)


def ask_agent(text):
    """Add the question to the chat. answer_last_question() answers it below, after the page is drawn."""
    if "שוק לחיפוש חלקים" not in text:
        text += f"\n(שוק לחיפוש חלקים: {MARKET_CODE})"
    text = fix_front_rear(text)
    ss.chat.append({"role": "user", "content": text})


def answer_last_question(model):
    """Runs whenever the last message has no answer. A click while the agent works makes Streamlit stop the
    run in the middle: the next run comes back here and answers, so a question is never left stuck."""
    history = [{"role": m["role"], "content": m["content"]} for m in ss.chat]
    try:
        with st.spinner("הסוכן מאבחן את התקלה ומחפש חלקים..."):
            out = run_agent(history, make_create_fn(model), ss.seen_urls)
        ss.chat.append({"role": "assistant", "content": car_not_found(out["steps"]) or out["answer"] or "לא התקבלה תשובה. נסו שוב.",
                        "steps": out["steps"], "pending": out["pending"], "requests": out["requests"]})
    except AgentError as e:
        ss.chat.pop()
        ss.error = str(e)                   # shown after the rerun, so the message does not disappear
    except Exception as e:
        ss.chat.pop()
        ss.error = "אירעה תקלה לא צפויה. נסו שוב, או התחילו שיחה חדשה."
        print("Unexpected error:", repr(e))  # details go to the terminal, not to the user


# ---------------- sidebar
with st.sidebar:
    st.header("הגדרות")
    model = st.selectbox("מודל", model_labels())
    market = st.radio("איפה לחפש חלקים", ["ישראל", "ארה\"ב"], horizontal=True)
    MARKET_CODE = "IL" if market == "ישראל" else "US"
    st.button("שיחה חדשה", on_click=new_conversation, width="stretch")
    st.divider()
    if PARTS_FILE.exists():
        saved = pd.read_csv(PARTS_FILE)
        st.subheader(f"רשימת החלקים שלי ({len(saved)})")
        st.dataframe(saved[["part", "car"]].rename(columns={"part": "חלק", "car": "רכב"}), hide_index=True)
        st.download_button("הורדת הרשימה", PARTS_FILE.read_bytes(), "my_parts.csv", "text/csv", width="stretch")
        st.caption("הרשימה שלכם בלבד, ונמחקת כשסוגרים את הדף. כדי לשמור אותה, הורידו את הקובץ.")
    st.caption("האבחון הוא הערכה כללית ולא תחליף לבדיקה במוסך. בתקלות בלמים, היגוי ומתלים כדאי להיבדק לפני נסיעה.")

# ---------------- main
st.title("🔧 מוצא חלקי חילוף")
if ss.get("error"):
    st.error(ss.error)
    ss.error = None
if ss.get("note"):
    st.info(ss.note)
    ss.note = None
st.caption("כתבו איזה רכב יש לכם ומה הבעיה. הסוכן יגיד מה כנראה התקלה, איזה חלק צריך, ואיפה אפשר לקנות אותו.")

if ss.get("example"):
    name, ss.example = ss.example, None
    ask_agent(example_message(name, MARKET_CODE))
    st.rerun()

if ss.get("retype"):
    car, ss.retype = ss.retype, None
    first = next((m["content"] for m in ss.chat if m["role"] == "user"), "")
    fault = re.search(r"^תקלה: (.+)", first, re.M)            # the user's own words, if the form was used
    ask_agent(f"הרכב הנכון: {car}\nחפש שוב חלק לאותה תקלה" + (f": {fault[1]}" if fault else "."))
    st.rerun()

start = st.empty()                # one placeholder: the examples and the form disappear at once after a question
if not ss.chat:
    with start.container():
        st.markdown("**דוגמאות (לחיצה שולחת מיד):**")
        for col, name in zip(st.columns(len(EXAMPLES)), EXAMPLES):
            col.button(name, on_click=pick_example, args=(name,), width="stretch")

        with st.form("car_form"):
            c1, c2 = st.columns([1, 2])
            car = c1.text_input("רכב (יצרן ודגם) *", key="f_car", placeholder="למשל: טויוטה קורולה")
            fault = c2.text_area("מה הבעיה? *", key="f_fault", height=100,
                                 placeholder="למשל: הרכב חורק כשאני בולם")
            with st.expander("פרטים נוספים (לא חובה, משפר את הדיוק)"):
                a, b, c = st.columns(3)
                year = a.text_input("שנת ייצור", key="f_year", placeholder="2016")
                fuel = b.selectbox("סוג מנוע", list(FUELS), key="f_fuel")
                dtc = c.text_input("קוד שגיאה מהמחשב", key="f_dtc", placeholder="P0301")
                d, e = st.columns(2)
                engine = d.text_input("נפח מנוע", key="f_engine", placeholder="1.6")
                vin = e.text_input("מספר שלדה (VIN)", key="f_vin", placeholder="17 תווים")
            go = st.form_submit_button("מצא תקלה וחלק", type="primary", width="stretch")

        if go:
            if not car.strip() or not fault.strip():
                st.warning("צריך למלא לפחות את הרכב ואת תיאור הבעיה.")
            else:
                fixed = normalize_car(car)
                car_name = car_label(fixed) if fixed["make_en"] and fixed["model_en"] else car.strip()
                if fixed["fixed"]:
                    ss.note = f"תיקנתי את שם הרכב: \"{car.strip()}\" ← {car_name}"
                lines = [f"רכב: {car_name}", f"תקלה: {fault.strip()}", f"שוק לחיפוש חלקים: {MARKET_CODE}"]
                if year.strip():
                    lines.append(f"שנה: {year.strip()}")
                if FUELS[fuel]:
                    lines.append(f"סוג מנוע: {fuel} ({FUELS[fuel]})")
                if engine.strip():
                    lines.append(f"נפח מנוע: {engine.strip()}")
                if dtc.strip():
                    lines.append(f"קוד שגיאה: {dtc.strip()}")
                if vin.strip():
                    lines.append(f"VIN: {vin.strip()}")
                ask_agent("\n".join(lines))
                st.rerun()

for i, item in enumerate(ss.chat):
    with st.chat_message(item["role"]):
        if item["role"] == "assistant":
            show_turn(item, i)
        else:
            shown = re.sub(r"\n?\(?שוק לחיפוש חלקים: \w+\)?", "", item["content"]).strip()
            st.markdown(shown.replace("\n", "  \n"))

hint = ("שאלת המשך, למשל: \"זה לשנת 2012\" או \"תשמור לי את הקישור הראשון\"" if ss.chat
        else "או כתבו בחופשיות, למשל: \"יש לי קורולה 2016 והבלמים חורקים\"")
typed = st.chat_input(hint)
if typed:
    ask_agent(typed)
    st.rerun()

if ss.chat and ss.chat[-1]["role"] == "user":
    answer_last_question(model)
    st.rerun()

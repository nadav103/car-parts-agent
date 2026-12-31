"""Builds data/faults.json: the agent's fault knowledge base.

Each fault has:
  id, title_he, title_en          - name of the fault
  part_en, part_he                - the part that usually fixes it
  symptoms                        - list of groups; a group matches when ALL its word stems
                                    appear in the description (Hebrew stems are written
                                    without prefixes, so "בלימ" matches "בבלימה")
  dtc                             - OBD-II error codes that point to this fault
  fuel                            - "any" or "diesel" / "petrol"
  safety                          - True if driving with this fault can be dangerous
  check_he                        - what to check before buying the part

This is general guidance written for the course project, not a professional diagnosis.
Run: python data/build_faults.py
"""
import json
from pathlib import Path

F = []


def fault(id, title_he, title_en, part_he, part_en, symptoms, dtc=(), fuel="any", safety=False, check_he=""):
    F.append({"id": id, "title_he": title_he, "title_en": title_en, "part_he": part_he, "part_en": part_en,
              "symptoms": symptoms, "dtc": list(dtc), "fuel": fuel, "safety": safety, "check_he": check_he})


fault("brake_pads", "רפידות בלם שחוקות", "Worn brake pads", "רפידות בלם", "brake pads",
      [["חריק", "בלימ"], ["חורק", "בולם"], ["חורק", "בלימ"], ["חורק", "בלמ"], ["חריק", "בלמ"], ["חורק", "עוצר"], ["צפצו", "בלימ"], ["צפצו", "בולם"], ["שריק", "בלימ"],
       ["רפידות"], ["squeal", "brak"], ["grind", "brak"], ["brake", "pad"]],
      safety=True, check_he="לבדוק את עובי הרפידות ואת מצב הדיסקים.")
fault("brake_discs", "דיסקים עקומים או שחוקים", "Warped brake rotors", "דיסקים לבלמים", "brake rotors",
      [["רעיד", "בלימ"], ["רועד", "בולם"], ["רעיד", "הגה", "בלימ"], ["דוושת", "רועד"], ["vibrat", "brak"],
       ["pulsat", "brake"], ["rotor"]],
      safety=True, check_he="לבדוק עקמומיות ועובי מינימלי של הדיסקים.")
fault("battery", "מצבר חלש", "Weak battery", "מצבר", "car battery",
      [["לא", "מתניע", "לאט"], ["מתנע", "לאט"], ["קליק", "לא מתניע"], ["אורות", "חלש"], ["מצבר", "ריק"],
       ["מצבר"], ["slow", "crank"], ["dead", "battery"], ["won't start", "click"]],
      check_he="למדוד מתח מצבר (בסביבות 12.6V כשהרכב כבוי).")
fault("alternator", "אלטרנטור לא טוען", "Failing alternator", "אלטרנטור (דינמו)", "alternator",
      [["נורית", "מצבר", "נסיעה"], ["נורת", "מצבר"], ["מצבר", "מתרוקן"], ["אורות", "מהבהב"], ["דינמו"],
       ["אלטרנטור"], ["battery light", "driving"], ["alternator"]],
      check_he="למדוד מתח כשהמנוע פועל (בערך 13.8–14.5V).")
fault("starter", "מתנע תקול", "Faulty starter motor", "מתנע (סטרטר)", "starter motor",
      [["סטרטר"], ["מתנע", "לא מסתובב"], ["קליק אחד", "מצבר תקין"], ["starter"], ["single click", "no crank"]],
      check_he="לוודא קודם שהמצבר תקין.")
fault("ignition_coil", "סליל הצתה תקול (צילינדר אחד)", "Failed ignition coil", "סליל הצתה", "ignition coil",
      [["סליל"], ["קויל"], ["misfire", "cylinder"], ["ignition coil"]],
      dtc=["P0301", "P0302", "P0303", "P0304", "P0305", "P0306"],
      check_he="להחליף בין סלילים ולראות אם הקוד עובר לצילינדר אחר.")
fault("spark_plugs", "מצתים שחוקים", "Worn spark plugs", "מצתים", "spark plugs",
      [["מנוע", "מגמגם"], ["מנוע", "רועד"], ["מצתים"], ["מצת"], ["רעידות", "סרק"], ["rough idle"], ["spark plug"],
       ["misfire"]],
      dtc=["P0300"], fuel="petrol", check_he="לבדוק קילומטראז' מהחלפה אחרונה ומצב המצתים.")
fault("o2_sensor", "חיישן חמצן תקול", "Faulty oxygen sensor", "חיישן חמצן", "oxygen sensor",
      [["חיישן חמצן"], ["למבדה"], ["o2 sensor"], ["oxygen sensor"]],
      dtc=["P0130", "P0131", "P0133", "P0135", "P0136", "P0141"], check_he="לקרוא את הקוד המדויק כדי לדעת איזה חיישן.")
fault("catalytic", "ממיר קטליטי לא יעיל", "Failing catalytic converter", "ממיר קטליטי", "catalytic converter",
      [["ריח", "ביצים"], ["ממיר"], ["קטליטי"], ["catalytic"], ["rotten egg"]],
      dtc=["P0420", "P0430"], check_he="לפסול קודם תקלה בחיישן החמצן.")
fault("maf_sensor", "חיישן זרימת אוויר תקול", "Faulty MAF sensor", "חיישן זרימת אוויר (MAF)", "MAF sensor",
      [["גמגום", "האצה"], ["מגמגם", "לוחץ", "גז"], ["סרק", "לא יציב"], ["maf"], ["hesitat", "accelerat"]],
      dtc=["P0100", "P0101", "P0102", "P0103"], check_he="אפשר לנסות קודם לנקות את החיישן בתרסיס ייעודי.")
fault("thermostat", "תרמוסטט תקוע", "Stuck thermostat", "תרמוסטט", "thermostat",
      [["לא מתחמם"], ["מחוג", "חום", "נמוך"], ["חימום", "לא עובד"], ["תרמוסטט"], ["thermostat"], ["not warm"]],
      dtc=["P0128"], check_he="לבדוק את מפלס נוזל הקירור.")
fault("water_pump", "משאבת מים דולפת", "Leaking water pump", "משאבת מים", "water pump",
      [["משאבת מים"], ["נזיל", "קירור", "מלפנים"], ["water pump"], ["coolant", "leak", "front"]],
      check_he="לחפש נזילה מאזור המשאבה ורעש מהמסב שלה.")
fault("radiator", "רדיאטור דולף", "Leaking radiator", "רדיאטור", "radiator",
      [["מתחמם"], ["התחממות"], ["שלולית", "ירוק"], ["שלולית", "ורוד"], ["נוזל קירור", "יורד"], ["רדיאטור"],
       ["overheat"], ["radiator"]],
      check_he="לבדוק נזילות ואת פעולת מאוורר הרדיאטור.")
fault("serpentine_belt", "רצועת אביזרים שחוקה", "Worn serpentine belt", "רצועת אביזרים", "serpentine belt",
      [["חריק", "מנוע", "התנע"], ["צפצו", "מנוע", "בוקר"], ["רצוע"], ["squeal", "engine", "start"], ["serpentine"],
       ["belt"]],
      check_he="לבדוק סדקים ברצועה ואת המותח שלה.")
fault("wheel_bearing", "מיסב גלגל שחוק", "Worn wheel bearing", "מיסב גלגל", "wheel bearing",
      [["זמזום", "מהירות"], ["המהום", "מהירות"], ["רעש", "גלגל"], ["מיסב"], ["humm", "speed"], ["wheel bearing"]],
      safety=True, check_he="להרים את הרכב ולבדוק חופש בגלגל.")
fault("cv_joint", "ג'וינט (ציר הנעה) שחוק", "Worn CV joint", "ציר הנעה / ג'וינט", "CV axle",
      [["טקטוק", "פני"], ["נקישות", "סיבוב"], ["טקטוק", "סיבוב"], ["ג'וינט"], ["click", "turn"], ["cv joint"],
       ["cv axle"]],
      safety=True, check_he="לבדוק את גומיית המגן של הג'וינט (קרועה = שומן יוצא).")
fault("shock_absorbers", "בולמי זעזועים חלשים", "Worn shock absorbers", "בולמי זעזועים", "shock absorbers",
      [["קופץ"], ["קפיצות"], ["מתנדנד"], ["נדנוד"], ["בולמי זעזועים"], ["bounc"], ["shock absorber"]],
      check_he="ללחוץ על פינת הרכב: אם הוא קופץ יותר מפעם אחת, הבולם חלש.")
fault("control_arm", "תותבים / זרוע מתלה", "Worn control arm or bushings", "זרוע מתלה", "control arm",
      [["נקישות", "בורות"], ["חבטה", "מתלה"], ["רעש", "מתלה"], ["זרוע"], ["clunk", "bump"], ["control arm"]],
      safety=True, check_he="לבדוק חופש בתותבים ובמפרק הכדורי.")
fault("tie_rod", "קצה מוט היגוי רופף", "Worn tie rod end", "קצה מוט היגוי", "tie rod end",
      [["הגה", "רופף"], ["מושך", "צד"], ["שחיקה", "לא אחידה"], ["מוט הגה"], ["loose", "steering"], ["tie rod"]],
      safety=True, check_he="לבדוק חופש בהגה ולבצע כיוון פרונט אחרי ההחלפה.")
fault("power_steering", "משאבת הגה כוח", "Failing power steering pump", "משאבת הגה כוח", "power steering pump",
      [["הגה", "כבד"], ["יללה", "הגה"], ["power steering"], ["heavy", "steering"]],
      safety=True, check_he="לבדוק מפלס שמן הגה (ברכבים עם הגה הידראולי).")
fault("clutch", "מצמד מחליק", "Slipping clutch", "ערכת מצמד (קלאץ')", "clutch kit",
      [["מצמד"], ["קלאץ"], ["סל\"ד", "עולה", "לא מאיץ"], ["סלד", "עולה"], ["clutch"], ["slip", "rpm"]],
      check_he="רלוונטי לרכב עם תיבה ידנית.")
fault("fuel_pump", "משאבת דלק חלשה", "Weak fuel pump", "משאבת דלק", "fuel pump",
      [["נכבה", "נסיעה"], ["כוח", "עלי"], ["זמזום", "מיכל"], ["משאבת דלק"], ["fuel pump"], ["stall", "driving"]],
      dtc=["P0087", "P0230"], check_he="למדוד לחץ דלק לפני החלפה.")
fault("ac_compressor", "מזגן לא מקרר", "A/C not cooling", "מדחס מזגן", "AC compressor",
      [["מזגן", "לא מקרר"], ["מזגן", "חם"], ["מזגן", "אוויר חם"], ["ac", "not cold"], ["a/c", "warm"]],
      check_he="לבדוק קודם כמות גז במערכת: לעיתים קרובות מספיק מילוי.")
fault("cabin_filter", "פילטר מזגן סתום", "Clogged cabin air filter", "פילטר מזגן", "cabin air filter",
      [["ריח", "מזגן"], ["זרימ", "חלש"], ["פילטר מזגן"], ["cabin filter"], ["smell", "vent"]],
      check_he="זה חלק זול שקל להחליף לבד.")
fault("headlight_bulb", "נורת פנס שרופה", "Burnt headlight bulb", "נורת פנס ראשי", "headlight bulb",
      [["פנס", "לא דולק"], ["פנס", "קדמי", "לא עובד"], ["אור", "לא עובד"], ["נורה", "שרופה"], ["headlight", "out"], ["bulb"]],
      check_he="לבדוק את סוג הנורה בספר הרכב (H4, H7 וכו'). אם הנורה תקינה, צריך פנס שלם: כתבו \"אני צריך פנס קדמי\".")
fault("wiper_blades", "מגבים שחוקים", "Worn wiper blades", "להבי מגבים", "wiper blades",
      [["מגב"], ["wiper"]], check_he="למדוד את אורך המגב בכל צד.")
fault("egr_valve", "שסתום EGR סתום", "Clogged EGR valve", "שסתום EGR", "EGR valve",
      [["egr"], ["עשן", "שחור"], ["black smoke"]],
      dtc=["P0400", "P0401", "P0402", "P0403", "P0404"], check_he="לעיתים ניקוי מספיק במקום החלפה.")
fault("glow_plugs", "מצתי להט (דיזל)", "Failed glow plugs", "מצתי להט", "glow plugs",
      [["קשה", "להתניע", "קר"], ["לא מתניע", "בוקר", "דיזל"], ["מצתי להט"], ["glow plug"], ["hard start", "cold"]],
      dtc=["P0380", "P0670", "P0671"], fuel="diesel", check_he="רלוונטי רק למנוע דיזל.")
fault("muffler", "מפלט / משתיק פגוע", "Damaged muffler", "משתיק (מפלט)", "muffler",
      [["רעש", "אגזוז"], ["אגזוז", "רועש"], ["מפלט"], ["משתיק"], ["loud", "exhaust"], ["muffler"]],
      check_he="לחפש חור או חלודה במערכת הפליטה.")
fault("engine_mount", "תושבת מנוע", "Broken engine mount", "תושבת מנוע", "engine mount",
      [["רעידות", "חזקות", "סרק"], ["חבטה", "הילוך"], ["תושבת"], ["engine mount"], ["clunk", "gear"]],
      check_he="לבדוק תזוזה של המנוע כשמעבירים מ-D ל-R.")
fault("window_regulator", "מנגנון חלון תקול", "Failed window regulator", "מנגנון חלון חשמלי", "window regulator",
      [["חלון", "לא עולה"], ["חלון", "לא יורד"], ["חלון", "תקוע"], ["window", "stuck"], ["window regulator"]],
      check_he="לבדוק אם שומעים את המנוע של החלון כשלוחצים על המתג.")

fault("seat_belt", "חגורת בטיחות לא נגללת או לא ננעלת", "Seat belt does not retract or lock",
      "מנגנון גלילה של חגורת בטיחות", "seat belt retractor",
      [["חגור", "לא נגלל"], ["חגור", "לא חוזר"], ["חגור", "תקוע"], ["חגור", "לא ננעל"], ["חגור", "לא נסגר"],
       ["חגור", "לא נכנס"], ["חגור", "לא מתאימ"], ["חגור", "נתקע"], ["seat belt"]],
      safety=True, check_he="לבדוק שהאבזם נקי וננעל, ושהחגורה נגללת עד הסוף כשמשחררים אותה.")
fault("trunk_strut", "בוכנת תא מטען חלשה", "Weak trunk / tailgate strut", "בוכנת גז לתא מטען", "tailgate gas strut",
      [["תא מטען", "לא נשאר"], ["תא מטען", "נופל"], ["דלת אחורית", "נופלת"], ["בוכנ", "מטען"], ["tailgate", "strut"]],
      check_he="לבדוק אם הבוכנה מחזיקה את הדלת פתוחה, בעיקר בקור.")
fault("horn", "צופר לא עובד", "Horn does not work", "צופר", "horn",
      [["צופר", "לא עובד"], ["צופר", "לא מצפצף"], ["אין", "צופר"], ["horn", "not working"]],
      safety=True, check_he="לבדוק נתיך וממסר של הצופר לפני שמחליפים אותו.")
fault("door_lock", "נעילה מרכזית לא נועלת דלת", "Door lock actuator failed", "מנעול דלת חשמלי (אקטואטור)",
      "door lock actuator",
      [["דלת", "לא ננעלת"], ["נעיל", "מרכזית", "דלת"], ["דלת", "לא נפתחת"], ["door lock"]],
      check_he="לבדוק אם רק דלת אחת לא ננעלת (אקטואטור) או כולן (שלט/נתיך).")
fault("side_mirror", "מראה צד שבורה או לא זזה", "Broken side mirror", "מראה צד", "side mirror",
      [["מראה", "שבור"], ["מראה", "נשבר"], ["מראה", "לא זז"], ["מראה", "נסדק"], ["מראה", "נפל"], ["side mirror"]],
      safety=True, check_he="לבדוק אם צריך רק זכוכית או את כל יחידת המראה (עם חימום / קיפול חשמלי).")

out = Path(__file__).parent / "faults.json"
out.write_text(json.dumps(F, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {len(F)} faults to {out}")

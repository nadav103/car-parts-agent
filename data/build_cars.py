"""Builds data/cars.json: common car makes and models in Israel, in Hebrew and English.
Used to fix spelling mistakes in the car name ("סןויפט" -> Suzuki Swift) and to search in both languages.
Run: python data/build_cars.py
"""
import json
from pathlib import Path

# make_en: ([Hebrew spellings of the make], {model_en: [Hebrew spellings of the model]})
CARS = {
    "Toyota": (["טויוטה", "טויוטא"], {"Corolla": ["קורולה"], "Yaris": ["יאריס"], "RAV4": ["ראב 4", "ראב4", "רב 4"],
               "Camry": ["קאמרי", "קמרי"], "C-HR": ["סי אייץ' אר"], "Auris": ["אוריס"], "Prius": ["פריוס"],
               "Aygo": ["אייגו"], "Hilux": ["היילקס"], "Land Cruiser": ["לנד קרוזר"]}),
    "Hyundai": (["יונדאי", "יונדאיי"], {"i10": ["i10", "איי 10"], "i20": ["i20", "איי 20"], "i25": ["i25"],
                "i30": ["i30", "איי 30"], "Accent": ["אקסנט"], "Elantra": ["אלנטרה"], "Tucson": ["טוסון"],
                "Kona": ["קונה"], "Ioniq": ["איוניק"], "Getz": ["גטס"], "Santa Fe": ["סנטה פה"]}),
    "Kia": (["קיה", "קיא"], {"Picanto": ["פיקנטו"], "Rio": ["ריו"], "Ceed": ["סיד"], "Sportage": ["ספורטאז'", "ספורטאז"],
            "Niro": ["נירו"], "Sorento": ["סורנטו"], "Stonic": ["סטוניק"], "Forte": ["פורטה"], "Soul": ["סול"]}),
    "Mazda": (["מאזדה", "מזדה"], {"2": ["2"], "3": ["3"], "6": ["6"], "CX-3": ["cx3", "cx-3"], "CX-5": ["cx5", "cx-5"],
              "CX-30": ["cx30", "cx-30"]}),
    "Suzuki": (["סוזוקי"], {"Swift": ["סוויפט", "סויפט"], "Baleno": ["בלנו"], "Vitara": ["ויטרה"], "SX4": ["sx4"],
               "Celerio": ["סלריו"], "Alto": ["אלטו"], "Jimny": ["ג'ימני"], "Ignis": ["איגניס"]}),
    "Skoda": (["סקודה"], {"Octavia": ["אוקטביה", "אוקטבייה"], "Fabia": ["פביה"], "Superb": ["סופרב"],
              "Karoq": ["קארוק"], "Kodiaq": ["קודיאק"], "Rapid": ["ראפיד"], "Kamiq": ["קאמיק"]}),
    "Volkswagen": (["פולקסווגן", "פולקסוואגן"], {"Golf": ["גולף"], "Polo": ["פולו"], "Passat": ["פאסאט"],
                   "Tiguan": ["טיגואן"], "Jetta": ["ג'טה"], "T-Roc": ["טי רוק"]}),
    "Mitsubishi": (["מיצובישי"], {"Lancer": ["לנסר"], "Outlander": ["אאוטלנדר", "אוטלנדר"], "ASX": ["asx"],
                   "Attrage": ["אטראז'", "אטרז'"], "Space Star": ["ספייס סטאר"], "Eclipse Cross": ["אקליפס קרוס"]}),
    "Nissan": (["ניסאן", "ניסן"], {"Micra": ["מיקרה"], "Qashqai": ["קשקאי"], "Juke": ["ג'וק"], "Note": ["נוט"],
               "Sentra": ["סנטרה"], "X-Trail": ["אקס טרייל"]}),
    "Honda": (["הונדה"], {"Civic": ["סיוויק", "סיביק"], "Accord": ["אקורד"], "Jazz": ["ג'אז"], "CR-V": ["cr-v", "crv"], "HR-V": ["hr-v", "hrv"]}),
    "Chevrolet": (["שברולט"], {"Spark": ["ספארק"], "Cruze": ["קרוז"], "Aveo": ["אוואו"], "Trax": ["טראקס"],
                              "Malibu": ["מליבו", "מאליבו"], "Captiva": ["קפטיבה"], "Sonic": ["סוניק"]}),
    "Ford": (["פורד"], {"Focus": ["פוקוס"], "Fiesta": ["פיאסטה"], "Kuga": ["קוגה"], "Mondeo": ["מונדאו"],
                         "Transit": ["טרנזיט"], "Fusion": ["פיוז'ן", "פיוזן"]}),
    "Renault": (["רנו"], {"Clio": ["קליאו"], "Megane": ["מגאן"], "Captur": ["קפצ'ור", "קפצור"], "Kadjar": ["קדג'ר"]}),
    "Dacia": (["דאצ'יה", "דאציה"], {"Sandero": ["סנדרו"], "Duster": ["דאסטר"], "Logan": ["לוגאן"]}),
    "Peugeot": (["פיג'ו", "פיג׳ו", "פיגו"], {"208": ["208"], "2008": ["2008"], "308": ["308"], "3008": ["3008"]}),
    "Citroen": (["סיטרואן"], {"C3": ["c3"], "C4": ["c4"], "Berlingo": ["ברלינגו"]}),
    "Seat": (["סיאט"], {"Ibiza": ["איביזה"], "Leon": ["לאון"], "Arona": ["ארונה"], "Ateca": ["אטקה"]}),
    "Subaru": (["סובארו"], {"Impreza": ["אימפרזה"], "Forester": ["פורסטר"], "XV": ["xv"]}),
    "Opel": (["אופל"], {"Corsa": ["קורסה"], "Astra": ["אסטרה"], "Mokka": ["מוקה"]}),
    "Tesla": (["טסלה"], {"Model 3": ["מודל 3"], "Model Y": ["מודל y", "מודל וואי"]}),
    "BYD": (["ביוואידי"], {"Atto 3": ["אטו 3"], "Dolphin": ["דולפין"]}),
}

out = []
for make_en, (make_he, models) in CARS.items():
    out.append({"make_en": make_en, "make_he": make_he[0], "make_aliases": [make_en.lower()] + make_he,
                "models": [{"model_en": m, "model_he": he[0], "aliases": [m.lower()] + he} for m, he in models.items()]})
path = Path(__file__).parent / "cars.json"
path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {len(out)} makes, {sum(len(c['models']) for c in out)} models to {path}")

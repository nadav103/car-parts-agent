"""Model settings come from models.json; API keys come from environment variables
(.env on your computer, Secrets on Hugging Face Spaces / Streamlit Cloud)."""
import json
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

CONFIG = json.loads((Path(__file__).resolve().parent.parent / "models.json").read_text(encoding="utf-8"))
MODELS = CONFIG["models"]
MAX_STEPS = 8          # the agent stops after this many model requests in one run
TEMPERATURE = 0        # low temperature: we want consistent tool calls


def model_labels():
    return [m["label"] for m in MODELS]


def get_model(label):
    m = next((m for m in MODELS if m["label"] == label), None)
    if m is None:
        raise KeyError(f"Unknown model: {label}")
    p = CONFIG["providers"][m["provider"]]
    return {"label": label, "model": m["model"], "base_url": p["base_url"],
            "api_key_env": p["api_key_env"], "api_key": os.environ.get(p["api_key_env"], "")}

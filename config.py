import os
from datetime import date

from dotenv import load_dotenv

load_dotenv()

# OBS websocket settings
OBS_HOST = os.getenv("OBS_HOST", "localhost")
OBS_PORT = int(os.getenv("OBS_PORT", "4455"))
OBS_PASSWORD = os.getenv("OBS_PASSWORD", "")

# Storage directories
RECORDINGS_DIR = os.getenv("RECORDINGS_DIR", "./data/audio")
TRANSCRIPTS_DIR = os.getenv("TRANSCRIPTS_DIR", "./data/transcripts")
SUMMARIES_DIR = os.getenv("SUMMARIES_DIR", "./data/summaries")

# Configure providers independently for each environment. The fallback is
# optional and is only used after a technical failure in the primary provider.
# "mock" returns canned transcript/summary instantly for local UI testing.
PRIMARY_PROVIDER = os.getenv("PRIMARY_PROVIDER", "azure")
FALLBACK_PROVIDER = os.getenv("FALLBACK_PROVIDER", "").strip()

# --- Gemini ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Curated model list. The Gemini API does NOT expose pricing, so the per-1M
# token rates below are maintained by hand from the official pricing page
# (https://ai.google.dev/gemini-api/docs/pricing, last checked 2026-09-07).
# For this tool the cost drivers are audio input (the recording) and output
# (the transcript), so each entry carries an audio rate where Google bills one
# separately; audio_per_1m=None means audio is billed at the flat input rate.
# Pro models add a >200k-token tier not modelled here (meetings rarely exceed
# it). Gemini 3.8 Flash is the default: on a side-by-side run of the same
# meeting it separated speakers Gemini 3 Flash merged and got the domain terms
# right, at a lower price until the promotional rate lapses.
# Run the /models/available freshness check to spot newer models Google ships.
#
# Some models carry a promotional rate that expires on a known date, after
# which Google's list price applies. Those entries set "promo_until" (the last
# day the promotional rate is billed) alongside "list_input_per_1m" and
# "list_output_per_1m". _apply_promo_expiry() below swaps the list price in
# once that date has passed, so the rates the app serves stay correct without
# anyone editing this file in January.
MODELS = {
    "gemini": {
        "label": "Gemini 3 Flash",
        "model": "gemini-3-flash-preview",
        "input_per_1m": 0.50,
        "audio_per_1m": 1.00,
        "output_per_1m": 3.00,
    },
    "gemini-3.8-flash": {
        "label": "Gemini 3.8 Flash (recommended, newest)",
        "model": "gemini-3.8-flash",
        "input_per_1m": 0.75,
        "audio_per_1m": None,
        "output_per_1m": 3.75,
        "promo_until": "2026-12-31",
        "list_input_per_1m": 1.50,
        "list_output_per_1m": 7.50,
    },
    "gemini-3.7-flash": {
        "label": "Gemini 3.7 Flash",
        "model": "gemini-3.7-flash",
        "input_per_1m": 0.75,
        "audio_per_1m": None,
        "output_per_1m": 3.75,
        "promo_until": "2026-12-31",
        "list_input_per_1m": 1.50,
        "list_output_per_1m": 7.50,
    },
    "gemini-3.6-flash": {
        "label": "Gemini 3.6 Flash",
        "model": "gemini-3.6-flash",
        "input_per_1m": 0.75,
        "audio_per_1m": None,
        "output_per_1m": 3.75,
        "promo_until": "2026-12-31",
        "list_input_per_1m": 1.50,
        "list_output_per_1m": 7.50,
    },
    "gemini-2.5-flash": {
        "label": "Gemini 2.5 Flash",
        "model": "gemini-2.5-flash",
        "input_per_1m": 0.30,
        "audio_per_1m": 1.00,
        "output_per_1m": 2.50,
    },
    "gemini-3.1-flash-lite": {
        "label": "Gemini 3.1 Flash-Lite (cheapest)",
        "model": "gemini-3.1-flash-lite",
        "input_per_1m": 0.25,
        "audio_per_1m": 0.50,
        "output_per_1m": 1.50,
    },
    "gemini-3.5-flash-lite": {
        "label": "Gemini 3.5 Flash-Lite",
        "model": "gemini-3.5-flash-lite",
        "input_per_1m": 0.30,
        "audio_per_1m": None,
        "output_per_1m": 2.50,
    },
    "gemini-3.5-flash": {
        "label": "Gemini 3.5 Flash",
        "model": "gemini-3.5-flash",
        "input_per_1m": 1.50,
        "audio_per_1m": 1.50,
        "output_per_1m": 9.00,
    },
    "gemini-3.1-pro": {
        "label": "Gemini 3.1 Pro (highest quality)",
        "model": "gemini-3.1-pro-preview",
        "input_per_1m": 2.00,
        "audio_per_1m": None,
        "output_per_1m": 12.00,
    },
    "gemini-2.5-pro": {
        "label": "Gemini 2.5 Pro",
        "model": "gemini-2.5-pro",
        "input_per_1m": 1.25,
        "audio_per_1m": None,
        "output_per_1m": 10.00,
    },
}


def _apply_promo_expiry(models, today=None):
    """Replace promotional rates with list rates once the promo has expired.

    Mutates and returns `models`. A promo is billed through and including
    "promo_until", so the list price applies from the day after. Entries
    without "promo_until" are left untouched.
    """
    today = today or date.today()
    for cfg in models.values():
        promo_until = cfg.get("promo_until")
        if not promo_until:
            continue
        if today <= date.fromisoformat(promo_until):
            continue
        cfg["input_per_1m"] = cfg["list_input_per_1m"]
        cfg["output_per_1m"] = cfg["list_output_per_1m"]
    return models


_apply_promo_expiry(MODELS)

DEFAULT_MODEL = "gemini-3.8-flash"

# --- Azure ---
AZURE_SPEECH_KEY = os.getenv("AZURE_SPEECH_KEY", "")
AZURE_SPEECH_REGION = os.getenv("AZURE_SPEECH_REGION", "")
# MAI-Transcribe runs only in LLM Speech regions (e.g. northeurope), so it can
# need a separate Speech resource from the standard model. Falls back to the
# standard key/region when unset.
AZURE_SPEECH_MAI_KEY = os.getenv("AZURE_SPEECH_MAI_KEY", "") or AZURE_SPEECH_KEY
AZURE_SPEECH_MAI_REGION = os.getenv("AZURE_SPEECH_MAI_REGION", "") or AZURE_SPEECH_REGION

# Azure transcription models. "azure" is the original key and stays valid so
# existing transcript versions and API callers keep working.
AZURE_MODELS = {
    "mai-transcribe-2": {"label": "MAI-Transcribe-2 (preview, recommended)", "enhanced_model": "MAI-Transcribe-2"},
    "azure": {"label": "Azure Speech standard", "enhanced_model": None},
}
AZURE_DEFAULT_MODEL = os.getenv(
    "AZURE_DEFAULT_MODEL",
    "mai-transcribe-2" if os.getenv("AZURE_SPEECH_MAI_KEY") else "azure",
)
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "")
AZURE_OPENAI_KEY = os.getenv("AZURE_OPENAI_KEY", "")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-6-luna")

# Web server port
PORT = int(os.getenv("PORT", "8080"))

# --- Export integrations ---
CONFLUENCE_URL = os.getenv("CONFLUENCE_URL", "")            # e.g. https://yourcompany.atlassian.net
CONFLUENCE_EMAIL = os.getenv("CONFLUENCE_EMAIL", "")        # Atlassian account email
CONFLUENCE_TOKEN = os.getenv("CONFLUENCE_TOKEN", "")        # Atlassian API token
CONFLUENCE_SPACE_KEY = os.getenv("CONFLUENCE_SPACE_KEY", "")       # e.g. "AO"
CONFLUENCE_PARENT_PAGE_ID = os.getenv("CONFLUENCE_PARENT_PAGE_ID", "")  # parent page ID

NOTION_TOKEN = os.getenv("NOTION_TOKEN", "")            # Notion Integration Token
NOTION_DATABASE_ID = os.getenv("NOTION_DATABASE_ID", "") # Notion database to add pages to

# Set to "true" to include the full transcript in Confluence/Notion exports (default: false = summary only)
EXPORT_INCLUDE_TRANSCRIPT = os.getenv("EXPORT_INCLUDE_TRANSCRIPT", "false").lower() == "true"

# Dev/debug only: if set, shows a "Load test file" button in the UI
TEST_FILE_PATH = os.getenv("TEST_FILE_PATH", "")

import os
from dotenv import load_dotenv
import yaml

load_dotenv()

with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

KAREN_API_ACCESS_KEY = os.getenv("KAREN_API_ACCESS_KEY")

#######################
# Deployment Settings #
#######################

USE_GCS = os.getenv("USE_GCS", "false").lower() == "true"
GCS_BUCKET_NAME = os.getenv("GCS_BUCKET_NAME")

##############
# LLM Config #
##############

DEEPSEEK_R1_CONFIG = cfg["deepseek_r1"]
MINILM_CONFIG = cfg["minilm"]
MINILM_CONFIG["model_path"] = os.getenv("MINILM_MODEL_PATH", MINILM_CONFIG["model_path"])

# Other global settings (e.g., logging level, API keys)
DEBUG = cfg["debug"]
SIMILARITY_THRESHOLD = cfg["similarity_threshold"]
LLM_SERVER_URL = os.getenv("LLM_SERVER_URL", "http://localhost:8100")


####################
# DISCORD SETTINGS #
####################

DISCORD_BOT_TOKEN = os.getenv("DISCORD_BOT_TOKEN")
ALLOWED_USERS = os.getenv("ALLOWED_CHANNEL_ID")
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_URL")

#################
# GROQ SETTINGS #
#################

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = cfg["groq_model"]

# local, groq, add any other
LLM_SERVICE = cfg["llm_service"]
LOCAL_MODEL = cfg["local_model"]

##################################
# Short term memory context size #
##################################

SHORT_TERM_MEM = cfg['short_term_memory']
LONG_TERM_MEM = cfg['long_term_memory']

###################
# Celery SETTINGS #
###################

CELERY_BROKER_URL = os.getenv("CELERY_BROKER_URL", cfg["celery"]["broker_url"])
CELERY_BACKEND_URL = os.getenv("CELERY_BACKEND_URL", cfg["celery"]["backend"])
CELERY_TIMEZONE = cfg["celery"]["timezone"]

###################
# Runtime Settings #
###################

KAREN_MODE = "online"  # overwritten by container on startup

##################
# Voice Settings #
##################

active_persona = cfg['personality']
ACTIVE_PERSONALITY = cfg['personality']
persona_config = cfg['personas'][active_persona]

engine = persona_config['engine']
engine_config = persona_config.get(engine, {})

# Flat, engine-agnostic VOICE dict that speaker.py already expects
VOICE = {
    "engine": engine,
    "speak": cfg.get("speak", True),
    engine: engine_config,   # e.g. VOICE["pocket"]["wav_file_path"]
}

# "sr" (SpeechRecognition/Google, free) or "groq" (whisper-large-v3, more accurate)
STT_SERVICE = cfg.get("stt_service", "sr")

# "voice" (mic via Listen()) or "text" (typed input(), for testing)
INPUT_MODE = cfg.get("input_mode", "voice")

VERONICA_API_KEY = os.environ.get("VERONICA_API_KEY")

# ---------------------------------------------------------------------------
# Capability registry — one source of truth for what Karen can do.
# Feeds karenKnownSystems (conversation persona) and the router's action rules.
# Update here when Veronica gains/loses tools; prompts pick it up automatically.
# ---------------------------------------------------------------------------
INTERNAL_CAPABILITIES = [
    "Reminders — create, list, update, delete scheduled reminders",
    "Research — look up information on the web",
    "System — time, date, battery level",
]

EXTERNAL_SYSTEMS = {
    "Veronica": {
        "description": "an MCP server Karen connects to for external tool integrations",
        "capabilities": [
            "Gmail — send emails",
            "Spotify — play, pause, skip, queue music, and report what's playing",
        ],
    },
}

##################
# Veronica Tools #
##################

_MUSIC_TOOL_NAMES = {
    "veronica__search_track",
    "veronica__play",
    "veronica__pause",
    "veronica__next_track",
    "veronica__add_to_queue",
    "veronica__now_playing",
}

WORKSPACE_PATH = "./dummy_project"
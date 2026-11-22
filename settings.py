import os
from dotenv import load_dotenv
import yaml

load_dotenv()

CONFIG_PATH = "config.yaml"               # shared defaults, committed
LOCAL_CONFIG_PATH = "config.local.yaml"   # this machine's overrides, gitignored


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge `override` into `base`: nested dicts merge, anything else replaces."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config() -> dict:
    """
    config.yaml, with config.local.yaml (if present) deep-merged on top.

    Put machine-specific values — model paths, ports — in config.local.yaml
    (see config.local.example.yaml) instead of editing config.yaml.
    """
    with open(CONFIG_PATH, "r") as f:
        config = yaml.safe_load(f) or {}
    if os.path.exists(LOCAL_CONFIG_PATH):
        with open(LOCAL_CONFIG_PATH, "r") as f:
            config = _deep_merge(config, yaml.safe_load(f) or {})
    return config


# The one loaded config. Everything reads this rather than opening config.yaml.
CONFIG = load_config()
cfg = CONFIG

KAREN_API_ACCESS_KEY = os.getenv("KAREN_API_ACCESS_KEY")

#######################
# Deployment Settings #
#######################

USE_GCS = os.getenv("USE_GCS", "false").lower() == "true"
GCS_BUCKET_NAME = os.getenv("GCS_BUCKET_NAME")

##############
# LLM Config #
##############

# All LLM calls go to the gateway's OpenAI-compatible endpoint (see llm/client.py).
# LLM_SERVER_URL overrides llm.base_url (e.g. in docker-compose); the API key is
# Karen's virtual key from the gateway and lives only in .env.
LLM_CONFIG = dict(cfg["llm"])
LLM_CONFIG["base_url"] = os.getenv("LLM_SERVER_URL", LLM_CONFIG["base_url"])
LLM_SERVER_API_KEY = os.getenv("LLM_SERVER_API_KEY")

# Qdrant server (docker-compose service `qdrant`); QDRANT_URL overrides qdrant.url.
QDRANT_URL = os.getenv("QDRANT_URL", cfg["qdrant"]["url"])

MINILM_CONFIG = cfg["minilm"]
MINILM_CONFIG["model_path"] = os.getenv("MINILM_MODEL_PATH", MINILM_CONFIG["model_path"])

# Other global settings (e.g., logging level, API keys)
DEBUG = cfg["debug"]
SIMILARITY_THRESHOLD = cfg["similarity_threshold"]


####################
# DISCORD SETTINGS #
####################

DISCORD_BOT_TOKEN = os.getenv("DISCORD_BOT_TOKEN")
ALLOWED_USERS = os.getenv("ALLOWED_CHANNEL_ID")
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_URL")

##################################
# Short term memory context size #
##################################

SHORT_TERM_MEM = cfg['short_term_memory']

###################
# Celery SETTINGS #
###################

CELERY_BROKER_URL = os.getenv("CELERY_BROKER_URL", cfg["celery"]["broker_url"])
CELERY_BACKEND_URL = os.getenv("CELERY_BACKEND_URL", cfg["celery"]["backend"])
CELERY_TIMEZONE = cfg["celery"]["timezone"]

#############
# Reminders #
#############

# How a fired reminder reaches you, whatever --mode Karen runs in (config.yaml: reminders).
REMINDER_CHANNELS = cfg.get("reminders", {}).get("channels", ["discord", "speak", "events"])

############
# Episodes #
############

# Episodes (config.yaml: episodes): how the background builder runs, and how many recall shows.
EPISODES = cfg["episodes"]

# Facts (config.yaml: facts): how the background extractor runs, and how many recall shows.
FACTS = cfg["facts"]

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

# "voice" (mic via Listen()) or "text" (typed input(), for testing)
INPUT_MODE = cfg.get("input_mode", "voice")

VERONICA_API_KEY = os.environ.get("VERONICA_API_KEY")

# What Karen can do is no longer listed here: see core/capabilities.py
# (Karen's own capabilities plus the live MCP tools).

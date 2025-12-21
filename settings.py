import os
from dotenv import load_dotenv

load_dotenv()

##############
# LLM Config #
##############

DEEPSEEK_R1_CONFIG = {
    "model_path" : r"./llm/models/DeepSeek-R1-Distilled-Qwen-7B",
    "max_new_tokens": 12288,
    "top_p": 0.5,
    "top_k":50,
    "repeat_penalty": 1.15,
    "nctx" : 100000,
    "temperature": 0.7,
}

MINILM_CONFIG = {
    "model_path" : r"./llm/models/all-MiniLM-L6-v2",
    "embedding_dim": 384
}

# Other global settings (e.g., logging level, API keys)
DEBUG = True


####################
# DISCORD SETTINGS #
####################

DISCORD_BOT_TOKEN = os.getenv("DISCORD_BOT_TOKEN")
ALLOWED_USERS = os.getenv("ALLOWED_CHANNEL_ID")

#################
# GROQ SETTINGS #
#################

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# local, groq, add any other
LLM_SERVICE = "groq"
LOCAL_LLM_MODEL_NAME = "distill-qwen"
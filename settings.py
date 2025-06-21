

MINICHAT_CONFIG = {
    "model_path" : r".\llm\models\MiniChat-1.5-3B",
    "max_new_tokens": 512,
    "top_p": 0.9,
    "top_k":40,
    "repeat_penalty": 1.15,
    "nctx" : 2048,
    "temperature": 0.7,
}

ROBERTA_CONFIG = {
    "model_path" : r".\llm\models\Roberta-Intent"
}

MINILM_CONFIG = {
    "model_path" : r".\llm\models\all-MiniLM-L6-v2"
}

# Other global settings (e.g., logging level, API keys)
DEBUG = True
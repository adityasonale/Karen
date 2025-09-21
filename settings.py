MINICHAT_CONFIG = {
    "model_path" : r".\llm\models\MiniChat-1.5-3B",
    "max_new_tokens": 512,
    "top_p": 0.9,
    "top_k":40,
    "repeat_penalty": 1.15,
    "nctx" : 2048,
    "temperature": 0.7,
}

DEEPSEEK_R1_CONFIG = {
    "model_path" : r".\llm\models\DeepSeek-R1-Distilled-Qwen-7B",
    "max_new_tokens": 12288,
    "top_p": 0.5,
    "top_k":50,
    "repeat_penalty": 1.15,
    "nctx" : 100000,
    "temperature": 0.7,
}

ROBERTA_CONFIG = {
    "model_path" : r".\llm\models\Roberta-Intent"
}

MINILM_CONFIG = {
    "model_path" : r".\llm\models\all-MiniLM-L6-v2",
    "embedding_dim": 384
}

# Other global settings (e.g., logging level, API keys)
DEBUG = True


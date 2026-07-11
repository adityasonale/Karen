import time

from langchain_core.language_models import BaseChatModel
from settings import LLM_SERVICE, GROQ_MODEL, GROQ_API_KEY
from llm.providers.base import BaseLLMService
from utils.logger import get_logger

logger = get_logger(__name__)


def create_chat_model(model:str = None) -> BaseChatModel:
    if LLM_SERVICE == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model= model or GROQ_MODEL, api_key=GROQ_API_KEY, temperature=0)

    elif LLM_SERVICE == "local":
        raise NotImplementedError("Local model does not support tool calling yet.")

    else:
        raise ValueError(f"Unknown LLM service: '{LLM_SERVICE}'")


def invoke_with_tools(llm: BaseChatModel, messages: list, retries: int = 3, delay: int = 1):
    """
    Invoke a tool-bound chat model with retry/backoff on transient failures.
    Counterpart to get_llm_response() (llm_client.py) for the direct in-process
    invocation path ReAct agents use — see create_chat_model() above for why
    tool-calling bypasses the llm_server HTTP layer entirely.
    """
    for attempt in range(retries):
        try:
            return llm.invoke(messages)
        except Exception as e:
            error_str = str(e)
            is_retryable = (
                "tool_use_failed" in error_str or
                "503"             in error_str or
                "over capacity"   in error_str
            )
            if is_retryable and attempt < retries - 1:
                wait = delay * (2 ** attempt)
                logger.warning("Retrying tool-calling LLM invoke (%d/%d) in %ds", attempt + 1, retries, wait)
                time.sleep(wait)
                continue
            raise

def create_llm_service() -> BaseLLMService:
    if LLM_SERVICE == "groq":
        from llm.providers.groq_service import GroqService
        return GroqService()

    elif LLM_SERVICE == "local":
        from llm.providers.local_service import LocalService
        service = _load_local_model()
        return LocalService(service)

    else:
        raise ValueError(f"Unknown LLM service: '{LLM_SERVICE}'")


def _load_local_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, BitsAndBytesConfig
    from langchain_community.llms import HuggingFacePipeline
    from settings import DEEPSEEK_R1_CONFIG, LOCAL_MODEL
    import torch

    logger.info("Loading local LLM model...")

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True
    )

    autotokenizer = AutoTokenizer.from_pretrained(
        DEEPSEEK_R1_CONFIG["model_path"],
        trust_remote_code=True,
        local_files_only=True
    )

    if autotokenizer.pad_token is None:
        autotokenizer.pad_token = autotokenizer.eos_token

    automodel = AutoModelForCausalLM.from_pretrained(
        DEEPSEEK_R1_CONFIG["model_path"],
        device_map="auto",
        dtype=torch.float16,
        trust_remote_code=True,
        local_files_only=True,
        quantization_config=quantization_config
    )

    hf_pipeline = pipeline(
        "text-generation",
        model=automodel,
        tokenizer=autotokenizer,
        max_new_tokens=DEEPSEEK_R1_CONFIG["max_new_tokens"],
        temperature=DEEPSEEK_R1_CONFIG["temperature"],
        top_p=0.5,
        top_k=50,
        repetition_penalty=DEEPSEEK_R1_CONFIG["repeat_penalty"],
        do_sample=True,
        return_full_text=False,
        pad_token_id=autotokenizer.pad_token_id,
    )

    return HuggingFacePipeline(
        pipeline=hf_pipeline,
        model_kwargs={
            "n_ctx": DEEPSEEK_R1_CONFIG["nctx"],
            "seed": 3667,
        }
    )

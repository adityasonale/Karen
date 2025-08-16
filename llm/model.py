# from langchain_community.llms import LlamaCpp
# from langchain_core.callbacks import CallbackManager, StreamingStdOutCallbackHandler


# def load_llm():
#     callback_manager = CallbackManager([StreamingStdOutCallbackHandler()])
#     model = LlamaCpp(
#         model_path=r"D:\vs code\python\DeepLearning\Projects\Karen\v3\llm\llama-2\llama-2-7b-chat.Q8_0.gguf",
#         max_tokens=2000,
#         n_gpu_layers=15,
#         n_batch = 512,
#         temperature=0.5,
#         callback_manager=callback_manager,
#         verbose=True
#     )
#     return model

# from llm.custom_llm import CustomLLM
# from settings import LLAMA3_CONFIG

# def load_llm():

#     model = CustomLLM(
#         model_path=LLAMA3_CONFIG['model_path'],
#         max_new_tokens=LLAMA3_CONFIG['max_token'],
#         temperature=0.7,
#         top_p=0.9,
#         top_k=50,
#         repetition_penalty=1.1,
#     )
#     return model

from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline, BitsAndBytesConfig, AutoModelForSequenceClassification, TextClassificationPipeline
from settings import MINICHAT_CONFIG, ROBERTA_CONFIG, DEEPSEEK_R1_CONFIG
from langchain_community.llms import HuggingFacePipeline
import torch

def load_llm(llm_model_name = 'mini-chat'):

    if llm_model_name == 'mini-chat':
        quantize_model = '4-bit'

        print("LOADING MINICHAT...")

        # Setup quantization config
        quantization_config = None
        if quantize_model == '4-bit':
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True
            )

        # Load tokenizer
        autotokenizer = AutoTokenizer.from_pretrained(
            MINICHAT_CONFIG['model_path'],
            trust_remote_code=True,
            local_files_only=True
        )

        # Ensure padding token is set
        if autotokenizer.pad_token is None:
            autotokenizer.pad_token = autotokenizer.eos_token

        # Load model with quantization
        automodel = AutoModelForCausalLM.from_pretrained(
            MINICHAT_CONFIG['model_path'],
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True,
            local_files_only=True,
            quantization_config=quantization_config
        )

        # Create pipeline
        hf_pipeline = pipeline(
            "text-generation",
            model=automodel,
            tokenizer=autotokenizer,
            max_new_tokens=MINICHAT_CONFIG['max_new_tokens'],
            temperature=MINICHAT_CONFIG['temperature'],
            top_p=0.5,
            top_k=50,
            repetition_penalty=MINICHAT_CONFIG['repeat_penalty'],
            do_sample=True,
            return_full_text=False,
            pad_token_id=autotokenizer.pad_token_id,
        )

    elif llm_model_name == 'distill-qwen':
        quantize_model = '4-bit'

        print("LOADING QWEN...")

        # Setup quantization config
        quantization_config = None
        if quantize_model == '4-bit':
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True
            )

        # Load tokenizer
        autotokenizer = AutoTokenizer.from_pretrained(
            DEEPSEEK_R1_CONFIG['model_path'],
            trust_remote_code=True,
            local_files_only=True
        )

        # Ensure padding token is set
        if autotokenizer.pad_token is None:
            autotokenizer.pad_token = autotokenizer.eos_token

        # Load model with quantization
        automodel = AutoModelForCausalLM.from_pretrained(
            DEEPSEEK_R1_CONFIG['model_path'],
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True,
            local_files_only=True,
            quantization_config=quantization_config
        )

        # Create pipeline
        hf_pipeline = pipeline(
            "text-generation",
            model=automodel,
            tokenizer=autotokenizer,
            max_new_tokens=DEEPSEEK_R1_CONFIG['max_new_tokens'],
            temperature=DEEPSEEK_R1_CONFIG['temperature'],
            top_p=0.5,
            top_k=50,
            repetition_penalty=DEEPSEEK_R1_CONFIG['repeat_penalty'],
            do_sample=True,
            return_full_text=False,
            pad_token_id=autotokenizer.pad_token_id,
        )

    elif llm_model_name == 'roberta-intent':
        model_dir = ROBERTA_CONFIG['model_path']
        autotokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
        automodel = AutoModelForSequenceClassification.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)

        hf_pipeline = TextClassificationPipeline(
            model=automodel,
            tokenizer = autotokenizer
        )

        return hf_pipeline

    # Wrap into LangChain-compatible LLM
    llm = HuggingFacePipeline(
        pipeline=hf_pipeline,
        model_kwargs={
            "n_ctx": DEEPSEEK_R1_CONFIG['nctx'],
            "seed": 3667,
        }
    )

    return llm
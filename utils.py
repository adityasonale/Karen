import re
import faiss
import json
import numpy as np
from settings import MINILM_CONFIG

def create_vdb_empty():
    """
    Create an embedding vector to FAISS index.
    """
    index = faiss.IndexFlatL2(MINILM_CONFIG["embedding_dim"])
    return index

def add_to_vdb(index, embedding):
    """
    Add an embedding vector to the FAISS index.
    """
    vec = np.array([embedding]).astype("float32")
    old_count = index.ntotal
    index.add(vec)

    return old_count

def query_vdb(index, query_embedding, k=3):
    """
    Query the FAISS index with a given embedding.
    Returns distances and indices of top-k nearest neighbors.
    """

    query_vec = np.array([query_embedding]).astype("float32")
    distances, indices = index.search(query_vec, k)
    return distances[0], indices[0]

def format_conversation_memory(query, response):
    return f"User: {query}\nKaren: {response}"

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def _remove_emojis(text: str) -> str:
    """
    Remove emojis from the input text string.
    
    Args:
        text (str): Input text that may contain emojis
        
    Returns:
        str: Text with all emojis removed
    """
    # This pattern matches most modern emojis including skin tone modifiers
    emoji_pattern = re.compile(
        "["
        "\U0001F1E0-\U0001F1FF"  # flags (iOS)
        "\U0001F300-\U0001F5FF"  # symbols & pictographs
        "\U0001F600-\U0001F64F"  # emoticons
        "\U0001F680-\U0001F6FF"  # transport & map symbols
        "\U0001F700-\U0001F77F"  # alchemical symbols
        "\U0001F780-\U0001F7FF"  # Geometric Shapes Extended
        "\U0001F800-\U0001F8FF"  # Supplemental Arrows-C
        "\U0001F900-\U0001F9FF"  # Supplemental Symbols and Pictographs
        "\U0001FA00-\U0001FA6F"  # Chess Symbols
        "\U0001FA70-\U0001FAFF"  # Symbols and Pictographs Extended-A
        "\U00002702-\U000027B0"  # Dingbats
        "\U000024C2-\U0001F251" 
        "]+"
    )
    
    return emoji_pattern.sub('', text)

def preprocess_response(response:str) -> str:

    # Remove "AI: " or similar prefixes.
    response = re.sub(r"^(AI|Karen|Assistant):\s*", "", response, flags=re.IGNORECASE)

    # Remove or replace the greeting "Good day, Mr. Sonale"
    response = re.sub(r"\bGood day, Mr\.? Sonale\.?\s*", "", response, flags=re.IGNORECASE).strip()

    # Remove emojis
    response = _remove_emojis(response)
    return response.strip()

def get_reminder_json(reminder_response: str):
    try:
        start = reminder_response.find('{')
        end = reminder_response.rfind('}')

        if start != -1 and end != -1 and start < end:
            json_str = reminder_response[start:end + 1]
            return json.loads(json_str)

    except json.JSONDecodeError:
        pass

    # fallback default
    return {
        "title": "",
        "short_description": "",
        "date": "",
        "time": ""
    }
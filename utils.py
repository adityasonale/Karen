import re
import faiss
import json
from langchain_community.embeddings import HuggingFaceEmbeddings
import numpy as np
from sentence_transformers import SentenceTransformer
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

def retrieve_msg_short_term(short_term_mem, query_embd, k=3, threshold=0.0):

    """
    Retrieve the most similar messages from short-term memory based on cosine similarity.
    
    Args:
        short_term_mem: List of messages where each message has embedding at index 1:
        query_embd: Query embedding to compare against
        k: Number of top similar messages to retrieve (default: 3)
    
    Returns:
        List of messages including top-k similar ones plus the latest message
    """
    # Handle edge cases
    if not short_term_mem:
        return []
    
    if len(short_term_mem) == 1:
        return [short_term_mem[0]]
    
    # Calculate similarity scores for all messages except the last one
    similarity_scores = []
    short_term_mem = list(short_term_mem)
    for idx, mem in enumerate(short_term_mem[:-1]):
        score = cosine_similarity(mem[1], query_embd)  # Use mem[1] instead of mem[1:]
        # Only include messages above threshold
        if score >= threshold:
            similarity_scores.append((score, idx))
    
    # Sort by similarity score (descending) and take top-k
    similarity_scores.sort(key=lambda x: x[0], reverse=True)
    top_k_indices = [idx for _, idx in similarity_scores[:k]]
    
    # Retrieve corresponding messages
    top_k_messages = [short_term_mem[idx] for idx in top_k_indices]
    
    # Always include the latest message (avoid duplicates)
    latest_idx = len(short_term_mem) - 1
    if latest_idx not in top_k_indices:
        top_k_messages.append(short_term_mem[latest_idx])
    
    return top_k_messages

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
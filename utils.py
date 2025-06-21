<<<<<<< HEAD
import torch
import re
import unicodedata
from nltk.tokenize import sent_tokenize
from nltk.stem import WordNetLemmatizer
from settings import DeviceConfig
from torch.nn.utils.rnn import pad_sequence
import json
from typing import List, Union

class KarenDataset:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.word_to_idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx_to_word = {0: '<PAD>', 1: '<UNK>'}
        self.word_to_count = {}
        self.n_words = 2
        self.index_count = 2
        self.max_sentence_length = 0
        self.load_data()

    def add_word(self, word):
        if word not in self.word_to_idx:
            self.word_to_idx[word] = self.index_count
            self.word_to_count[word] = 1
            self.idx_to_word[self.n_words] = word
            self.n_words += 1
            self.index_count += 1
        
        else:
            self.word_to_count[word] += 1
            
    def add_sentence(self, sentence):
        sentence_length = len(sentence.split(' '))
        if sentence_length > self.max_sentence_length:
            self.max_sentence_length = sentence_length
        for word in sentence.split(' '):
            self.add_word(word)

    def save_data(self, data_file):
        data = {
            'word_to_idx': self.word_to_idx,
            'idx_to_word': self.idx_to_word,
            'word_to_count': self.word_to_count,
            'n_words': self.n_words,
            'index_count': self.index_count,
            'max_sentence_length': self.max_sentence_length
        }
        with open(data_file, 'w') as f:
            json.dump(data, f)

    def load_data(self, data_file = "./parameters.json"):
        try:
            with open(data_file, 'r') as f:
                content = f.read().strip()

                if not content:  # Check if the file is empty
                    print(f"{data_file} exists but contains no data. Starting with an empty dataset.")
                    return

                data = json.loads(content)
                self.word_to_idx = data['word_to_idx']
                self.idx_to_word = data['idx_to_word']
                self.word_to_count = data['word_to_count']
                self.n_words = data['n_words']
                self.index_count = data['index_count']
                self.max_sentence_length = data['max_sentence_length']
        except FileNotFoundError:
            print(f"{data_file} not found. Starting with an empty dataset.")
   

def unicode_to_ascii(s):
    return ''.join(
        c for c in unicodedata.normalize('NFD', s) 
        if unicodedata.category(c) != 'Mn')

def normalize_string(s):
    s = unicode_to_ascii(s.lower().strip())
    s = re.sub(r"([.!?])", r" \1", s)
    s = re.sub(r"[^a-zA-Z.!?]+", r" ", s)
    return s

def preprocessing(sentence):
    
    sentence = sentence.lower()
    sentence = re.sub(r"i'm", "i am", sentence)
    sentence = re.sub(r"he's", "he is", sentence)
    sentence = re.sub(r"she's", "she is", sentence)
    sentence = re.sub(r"it's", "it is", sentence)
    sentence = re.sub(r"that's", "that is", sentence)
    sentence = re.sub(r"what's", "that is", sentence)
    sentence = re.sub(r"where's", "where is", sentence)
    sentence = re.sub(r"how's", "how is", sentence)
    sentence = re.sub(r"\'ll", " will", sentence)
    sentence = re.sub(r"\'ve", " have", sentence)
    sentence = re.sub(r"\'re", " are", sentence)
    sentence = re.sub(r"\'d", " would", sentence)
    sentence = re.sub(r"\'re", " are", sentence)
    sentence = re.sub(r"won't", "will not", sentence)
    sentence = re.sub(r"can't", "cannot", sentence)
    sentence = re.sub(r"n't", " not", sentence)
    sentence = re.sub(r"'til", "until", sentence)
    sentence = re.sub(r"who's", "who is", sentence)
    sentence = re.sub(r"[-()\"#/@;:<>{}`+=~|.\,?]", "", sentence)

    return sentence

def index_from_sentence(sentence, dataset_class):
    return [dataset_class.word_to_idx.get(word, dataset_class.word_to_idx['<UNK>']) for word in sentence.split(' ')]

def tensors_from_sentence(sentence, dataset_class):
    if isinstance(sentence, torch.Tensor):
            return sentence.to(DeviceConfig.DEVICE)
        
    if isinstance(sentence, list) and all(isinstance(item, int) for item in sentence):
        indexed_sentence = sentence
    else:
        indexed_sentence = index_from_sentence(sentence, dataset_class)
    
    return torch.tensor(indexed_sentence, dtype=torch.long, device=DeviceConfig.DEVICE)

def collate_fn(batch):
    texts, labels = zip(*batch)
    
    # Pad sequences to the length of the longest text in the batch
    padded_texts = pad_sequence(texts, batch_first=True, padding_value=0)
    
    # Stack the labels into a tensor
    labels = torch.tensor(labels, dtype=torch.long)
    
    return padded_texts, labels


def pad_single_sentence(sentence: Union[List[int], torch.Tensor], max_length: int, padding_token: int = 0) -> torch.Tensor:
    """
    Pads a single sentence (list of token IDs or tensor) with a padding token up to the specified max length.
    
    Parameters:
    sentence (Union[List[int], torch.Tensor]): A list of token IDs (integers) or tensor representing the sentence.
    max_length (int): The length to pad the sentence to.
    padding_token (int): The token ID to use for padding (default is 0).
    
    Returns:
    torch.Tensor: The padded sentence as a tensor on the specified device.
    """
    if isinstance(sentence, list):
        sentence_tensor = torch.tensor(sentence, dtype=torch.long, device=DeviceConfig.DEVICE)
    elif isinstance(sentence, torch.Tensor):
        sentence_tensor = sentence.to(DeviceConfig.DEVICE)
    else:
        raise ValueError("Input must be a list of integers or a tensor")
    
    sentence_length = sentence_tensor.size(0)
    
    # If sentence is longer or equal to max_length, truncate it
    if sentence_length >= max_length:
        return sentence_tensor[:max_length]
    
    # If sentence is shorter, pad with the padding token
    padding = torch.full((max_length - sentence_length,), padding_token, dtype=torch.long, device=DeviceConfig.DEVICE)
    return torch.cat((sentence_tensor, padding))
=======
import re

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
>>>>>>> v3-dev

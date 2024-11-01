# dataloader.py
import torch
from torch.utils.data import DataLoader, TensorDataset
from torch.nn.utils.rnn import pad_sequence

# Example tokenizer (you can replace this with your own)
def simple_tokenizer(text):
    # This is just a basic tokenizer that splits on spaces. Replace with a real tokenizer.
    return [ord(char) for char in text]

# Function to prepare the dataset and DataLoader
def get_dataloader(texts, labels, batch_size=32, padding_value=0, shuffle=True):
    # Step 1: Tokenize the text data
    tokenized_texts = [torch.tensor(simple_tokenizer(text), dtype=torch.long) for text in texts]
    
    # Step 2: Convert labels to tensor
    labels = torch.tensor(labels, dtype=torch.long)
    
    # Step 3: Create a custom collate function for padding
    def collate_fn(batch):
        texts, labels = zip(*batch)
        padded_texts = pad_sequence(texts, batch_first=True, padding_value=padding_value)
        labels = torch.tensor(labels, dtype=torch.long)
        return padded_texts, labels
    
    # Step 4: Create a TensorDataset
    dataset = TensorDataset(torch.stack(tokenized_texts), labels)
    
    # Step 5: Create the DataLoader
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    
    return dataloader

import pandas as pd
import torch
from utils import *
from settings import DatasetConfig, DeviceConfig
from torch.nn.utils.rnn import pad_sequence
import json
from karen_tensor_pipeline.dataset_creation import DatasetCreation

class KarenTrainingTensor:
    def __init__(self, path):
        self.data = None
        self.karen_dataset = KarenDataset()
        
        try:
            # Attempt to read the CSV file
            self.data = pd.read_csv(path)
            print("Data loaded successfully from:", path)
        except FileNotFoundError:
            print(f"Error: The file was not found at the specified path: {path}")
            raise  # Re-raise the exception for further handling if needed
        except pd.errors.EmptyDataError:
            print("Error: The file is empty.")
            raise
        except Exception as e:
            print(f"An unexpected error occurred while loading the data: {e}")
            raise

    def create_tensors(self):

        try:
            print("Initializing Tensor creation process...")

            # Loop through each sentence in the DataFrame
            for sentence in self.data['pattern']:
                self.karen_dataset.add_sentence(sentence)

            for sentence in self.data['response']:
                self.karen_dataset.add_sentence(sentence)

            dataset = self.data[["intent", "pattern"]]
            dataset = dataset.drop_duplicates()

            # Convert intent labels to indices
            dataset['intent'] = dataset['intent'].apply(lambda x: DatasetConfig.intent_to_idx.get(x, -1))
            if dataset['intent'].isnull().any():
                print("Warning: Some intents were not found in the mapping and have been set to -1.")

            X_train = dataset['pattern'].values
            y_train = dataset['intent'].values

            # Convert sentences to tensors
            X_train_tensors = [tensors_from_sentence(sentence, self.karen_dataset) for sentence in X_train]

            # Convert intent labels to tensors
            y_train_tensors = torch.tensor(y_train, dtype=torch.long, device=DeviceConfig.DEVICE)

            # Pad the sentence tensors
            X_train_tensors_padded = pad_sequence(X_train_tensors, padding_value=0, batch_first=True).to(DeviceConfig.DEVICE)

            print("Saving the tensors...")

            # Save tensors to files
            torch.save(X_train_tensors_padded, "./datasets/tensors/X_train.pt")
            torch.save(y_train_tensors, "./datasets/tensors/y_train.pt")

            print("Tensor saved successfully...")
        except Exception as e:
            print(f"Failed during tensor creation or saving: {e}")
            return

        try:
            print("Saving dataset details...")
            self.karen_dataset.save_data("./parameters.json")
            print("Dataset details saved successfully...")
        except Exception as e:
            print(f"Failed to save dataset details: {e}")

# Example usage
if __name__ == "__main__":
    try:
        karen_dataset = KarenTrainingTensor(DatasetConfig.TRAINING_DATASET_PATH)
        karen_dataset.create_tensors()
    except Exception as e:
        print(f"An error occurred in the main process: {e}")
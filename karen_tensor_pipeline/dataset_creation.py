import os
import json
import pandas as pd
from utils import preprocessing
from settings import DatasetConfig


class DatasetCreation:
    def __init__(self):
        self.base_dataset_path = DatasetConfig.BASE_DATASET_PATH
        self.training_data_path = DatasetConfig.TRAINING_DATASET_PATH

    def create_dataset(self):
        if os.path.exists(self.base_dataset_path):

            json_dataset = json.load(open(self.base_dataset_path, 'r'))

            rows = []

            for intent in json_dataset['intents']:
                for pattern in intent['patterns']:
                    for response in intent['responses']:
                        rows.append({
                            'intent' : intent['tag'],
                            'pattern' : pattern,
                            'response' : response,
                            'functional' : intent['functional']
                        })

            # Create DataFrame
            df = pd.DataFrame(rows)

            df['pattern'] = df['pattern'].apply(preprocessing)

            df.to_csv(f'{self.training_data_path}', index=False)
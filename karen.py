import torch
from utils import KarenDataset, preprocessing, tensors_from_sentence, pad_single_sentence
from torch.nn.utils.rnn import pad_sequence
from models.karenV2_1_intent_classifier import KarenIntentClassifierSelfAttention, KarenIntentClassifier, KarenIntentClassifierMultiHeadAttention
from settings import *
from modules.speech_recognition_module import Listen
from modules.response_module import Speak
import json
import random
from modules.function_module import FunctionExecution
from dotenv import load_dotenv
import os

load_dotenv()

embedding_dim = int(os.getenv('EMBEDDING_DIM'))
num_heads = int(os.getenv('NUM_HEADS'))
num_classes = int(os.getenv('NUM_CLASSES'))
n_layers= int(os.getenv('NUM_LAYERS'))
hidden_size= int(os.getenv('HIDDEN_SIZE'))


# Chatbot class with persistent dataset and model
class Karen:
    def __init__(self, model_path):
        # Load dataset and model once during initialization
        self.dataset = KarenDataset()
        self.model = self.load_model(model_path)

        if self.model is not None:
            self.model.eval()

        with open(DatasetConfig.BASE_DATASET_PATH) as f:
            intents = json.load(f)['intents']
            self.intents_dict = {intent['tag']: intent['responses'] for intent in intents}


    def load_model(self, model_path):
        # Loading the model only once
        if os.path.exists(model_path):
            model_type = model_path.split('_')[-1][:-4]

            if model_type == 'self-attention':
                model = KarenIntentClassifierSelfAttention(
                    vocab_size=self.dataset.index_count, 
                    embedding_dim=embedding_dim, 
                    num_classes=num_classes
                )
            elif model_type == 'multi-head':
                model = KarenIntentClassifierMultiHeadAttention(
                    vocab_size=self.dataset.index_count, 
                    embedding_dim=embedding_dim, 
                    num_heads=num_heads,
                    num_classes=num_classes
                )
            else:
                model = KarenIntentClassifier(
                    vocab_size=self.dataset.index_count, 
                    embedding_dim=embedding_dim, 
                    n_layers=n_layers,
                    hidden_size=hidden_size,
                    num_classes=num_classes
                )
            model.load_state_dict(torch.load(model_path, weights_only=True))
            return model.to(DeviceConfig.DEVICE)
        
        print("Model path does not exist...")
        return None

    def predict_intent(self, sentence):
        # Preprocess the input sentence
        sentence = preprocessing(sentence)

        # Convert sentence to tensor
        sentence_tensor = tensors_from_sentence(sentence=sentence, dataset_class=self.dataset)

        # Pad the sentence tensor
        padded_sentence_tensor = pad_single_sentence(sentence=sentence_tensor, max_length=self.dataset.max_sentence_length, padding_token=0)

        # Prepare input for the model
        input_tensor = padded_sentence_tensor.view(1, -1).to(DeviceConfig.DEVICE)

        # Perform prediction
        with torch.no_grad():
            prediction = self.model(input_tensor)
            predicted_class = torch.argmax(prediction, dim=1)

        # Get intent from predicted class index
        intent = DatasetConfig.idx_to_intent[predicted_class.item()]
        functional = DatasetConfig.intent_to_functionality.get(intent)
        return intent, functional
    
    def get_intent_response(self, intent_tag):

        if intent_tag in self.intents_dict:
            # Select a random response from the list of responses
            return random.choice(self.intents_dict[intent_tag])
        return "Sorry, I don't understand."


# Main function to interact with the chatbot
def run(model_name):
    # Initialize chatbot (this loads the dataset and model once)
    chatbot = Karen(model_path=f'./saved_models/{model_name}.pth')

    while True:
        # Get user input
        # user_input = input("You: ")
        query = Listen()

        # Exit condition
        if query.lower() in ['exit', 'quit']:
            print("Exiting Karen...")
            Speak("goodbye sir...")
            break

        # Get the predicted intent
        intent, functional = chatbot.predict_intent(query)
        response = chatbot.get_intent_response(intent)
        print("Intent:",intent)
        Speak(response)
        if intent == 'chatbot_goodbye':
            functional = False
        if functional:
            FunctionExecution(intent)

if __name__ == "__main__":
    run()

from karen_tensor_pipeline.dataset_creation import DatasetCreation
from karen_tensor_pipeline.tensor_creation import KarenTrainingTensor
from karen import run, Karen
from settings import *
from train import KarenTrainer
from models.karenV2_1_intent_classifier import  KarenIntentClassifierSelfAttention, KarenIntentClassifierMultiHeadAttention, KarenIntentClassifier
from utils import KarenDataset
from discordwebhook import Discord # type: ignore
from modules.discord_bot import DiscordBot
from modules.speech_recognition_module import Listen
from modules.response_module import Speak
from modules.function_module import FunctionExecution

from dotenv import load_dotenv

load_dotenv()

embedding_dim = int(os.getenv('EMBEDDING_DIM'))
num_heads = int(os.getenv('NUM_HEADS'))
num_classes = int(os.getenv('NUM_CLASSES'))
n_layers= int(os.getenv('NUM_LAYERS'))
hidden_size= int(os.getenv('HIDDEN_SIZE'))
learning_rate = float(os.getenv('LEARNING_RATE'))
epochs = int(os.getenv('NUM_EPOCHS'))
batch_size = int(os.getenv('BATCH_SIZE'))

def start_karen(model_name):
    print("💻 Initializing system... Please hold on.")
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
            result = FunctionExecution(intent)
            if result == 'activate-bot-mode':
                run_discord_bot()

def update_dataset():
    print("Updating dataset...")
    try:
        dataset = DatasetCreation()
        dataset.create_dataset()
        karen_dataset = KarenTrainingTensor(DatasetConfig.TRAINING_DATASET_PATH)
        karen_dataset.create_tensors()
        discord = Discord(url=os.getenv('DISCORD_URL'))
        discord.post(content="Database Updated for Karen v2.1.")
    except Exception as e:
        print(f"An error occurred in the main process: {e}")

def train_model(model_name, model_type=None):
    print("Starting training pipeline...")
    dataset = KarenDataset()

    if model_type == 'multi-head':
        trainer = KarenTrainer(model=KarenIntentClassifierMultiHeadAttention(vocab_size=dataset.index_count, embedding_dim=embedding_dim,num_classes=num_classes, num_heads=4))
    elif model_type == 'self-attention':
        trainer = KarenTrainer(model=KarenIntentClassifierSelfAttention(vocab_size=dataset.index_count, embedding_dim=embedding_dim, num_classes=num_classes))
    else:
        trainer = KarenTrainer(model=KarenIntentClassifier(vocab_size=dataset.index_count, embedding_dim=embedding_dim, num_classes=num_classes, hidden_size=hidden_size, bidirectional=True, n_layers=n_layers))

    X_train = torch.load("./datasets/tensors/X_train.pt", weights_only=True)
    y_train = torch.load("./datasets/tensors/y_train.pt", weights_only=True)

    dataloader = trainer.create_tensor_dataset(X_train,y_train)

    trainer.train(dataloader)
    trainer.save_model(model_name=model_name, model_type=model_type)


def run_discord_bot(model_name:str='first_model_99_multi-head'):

    karen = Karen(model_path=f'./saved_models/{model_name}.pth')
    karen_bot = DiscordBot(karen)
    karen_bot.run()
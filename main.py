import argparse
import sys
from karen_tensor_pipeline.dataset_creation import DatasetCreation
from karen_tensor_pipeline.tensor_creation import KarenTrainingTensor
from karen import run
from settings import *
from train import KarenTrainer
from models.karenV2_1_intent_classifier import  KarenIntentClassifierSelfAttention, KarenIntentClassifierMultiHeadAttention, KarenIntentClassifier
from utils import KarenDataset
from discordwebhook import Discord # type: ignore
from modules import discord_bot

def update_dataset():
    print("Updating dataset...")
    try:
        dataset = DatasetCreation()
        dataset.create_dataset()
        karen_dataset = KarenTrainingTensor(DatasetConfig.TRAINING_DATASET_PATH)
        karen_dataset.create_tensors()
    except Exception as e:
        print(f"An error occurred in the main process: {e}")

def train_model(model_name, model_type=None):
    print("Starting training pipeline...")
    dataset = KarenDataset()

    if model_type == 'multi-head':
        trainer = KarenTrainer(model=KarenIntentClassifierMultiHeadAttention(vocab_size=dataset.index_count, embedding_dim=ModelConfig.EMBEDDING_DIM,num_classes=ModelConfig.NUM_CLASSES, num_heads=4))
    elif model_type == 'self-attention':
        trainer = KarenTrainer(model=KarenIntentClassifierSelfAttention(vocab_size=dataset.index_count, embedding_dim=ModelConfig.EMBEDDING_DIM, num_classes=ModelConfig.NUM_CLASSES))
    else:
        trainer = KarenTrainer(model=KarenIntentClassifier(vocab_size=dataset.index_count, embedding_dim=ModelConfig.EMBEDDING_DIM, num_classes=ModelConfig.NUM_CLASSES, hidden_size=ModelConfig.HIDDEN_SIZE, bidirectional=True, n_layers=ModelConfig.NUM_LAYERS))

    X_train = torch.load("./datasets/tensors/X_train.pt", weights_only=True)
    y_train = torch.load("./datasets/tensors/y_train.pt", weights_only=True)

    dataloader = trainer.create_tensor_dataset(X_train,y_train)

    trainer.train(dataloader)
    trainer.save_model(model_name=model_name, model_type=model_type)

def start_karen(model_name):
    print("💻 Initializing system... Please hold on.")
    run(model_name)

def main():

    parser = argparse.ArgumentParser(description="Karen AI Command Line Interface")
    parser.add_argument('action', choices=['update-dataset', 'train', 'online', 'bot-online'], help='Action to perform')
    parser.add_argument('--model', choices=['multi-head','self-attention'], help='Model type.')
    parser.add_argument('--model-name', type=str, help='Name of the model')
    parser.add_argument('--load-model', type=str, help='Path to the pre-trained model to load (optional)')

    args = parser.parse_args()

    if args.action == 'update-dataset':
        update_dataset()
        discord = Discord(url=SystemConfig.DISCORD_URL)
        discord.post(content="Database Updated for Karen v2.1.")

    elif args.action == 'train':
        if args.model == 'multi-head':
            train_model(model_name=args.model_name,model_type='multi-head')
        elif args.model == 'self-attention':
            train_model(model_name=args.model_name, model_type='self-attention')
        else:
            train_model(model_name=args.model_name)
        discord = Discord(url=SystemConfig.DISCORD_URL)
        discord.post(content="Karen v2.1 Training Complete.")
        
    elif args.action == 'online':
        start_karen(model_name=args.load_model)

    elif args.action == 'bot-online':
        discord_bot.run_bot()

    else:
        print("Invalid argument. Use 'update_dataset', 'train', or 'online'.")

if __name__ == "__main__":
    main()

import os
import torch
import torch.optim as optim
import torch.nn as nn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

class DatasetConfig:
    # Define the paths relative to BASE_DIR
    DATASET_DIR_PATH = os.path.join(BASE_DIR, 'datasets')
    BASE_DATASET_NAME = "chatbot_dataset.json"
    TRAINING_DATASET_NAME = "training_dataset.csv"
    TRAINING_DATASET_PATH = os.path.join(DATASET_DIR_PATH, TRAINING_DATASET_NAME)
    BASE_DATASET_PATH = os.path.join(DATASET_DIR_PATH, BASE_DATASET_NAME)

    intent_to_idx = {
        'greeting': 0,
        'jokes': 1,
        'chatbot_goodbye': 2,
        'programmer': 3,
        'insult': 4,
        'activity': 5,
        'exclaim': 6,
        'greetreply': 7,
        'date': 8,
        'time': 9,
        'google': 10,
        'youtube': 11,
        'stackoverflow': 12,
        'battery_level': 13,
        'cpu_temperature': 14,
        'activate_gesture_recognition': 15,
        'deactivate_gesture_recognition': 16,
        'switch_to_bot_mode': 17,
        'deactivate_bot_mode': 18
    }

    idx_to_intent = {
        0: 'greeting',
        1: 'jokes',
        2: 'chatbot_goodbye',
        3: 'programmer',
        4: 'insult',
        5: 'activity',
        6: 'exclaim',
        7: 'greetreply',
        8: 'date',
        9: 'time',
        10: 'google',
        11: 'youtube',
        12: 'stackoverflow',
        13: 'battery_level',
        14: 'cpu_temperature',
        15: 'activate_gesture_recognition',
        16: 'deactivate_gesture_recognition',
        17: 'switch_to_bot_mode',
        18: 'deactivate_bot_mode'
    }

    intent_to_functionality = {
        'greeting': False,
        'jokes': False,
        'chatbot_goodbye': True,
        'programmer': False,
        'insult': False,
        'activity': False,
        'exclaim': False,
        'greetreply': False,
        'date': True,
        'time': True,
        'google': True,
        'youtube': True,
        'stackoverflow': True,
        'battery_level': True,
        'cpu_temperature': True,
        'activate_gesture_recognition': True,
        'deactivate_gesture_recognition': True,
        'deactivate_bot_mode': True,
        'switch_to_bot_mode': True

    }

class ModelConfig(DatasetConfig):
    
    EMBEDDING_DIM = 256
    NUM_LAYERS = 2
    HIDDEN_SIZE = 256
    NUM_CLASSES = len(DatasetConfig.intent_to_idx)

    MODEL_CHECKPOINT = './saved_models'

# Optimizer Configuration
class OptimizerConfig:
    NAME = "Adam"
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 1e-5


# Scheduler settings
class SchedulerConfig:
    NAME = "StepLR"
    STEP_SIZE = 10
    GAMMA = 0.1

# Training settings
class TrainingConfig:
    NUM_EPOCHS = 30
    LOG_INTERVAL = 100
    SAVE_MODEL = True
    CHECKPOINT_DIR = "checkpoints/"
    EARLY_STOPPING = True
    PATIENCE = 5
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001

class DeviceConfig:
    # Check if CUDA (GPU) is available, else fallback to CPU
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # DEVICE = torch.device("cpu")

    # If using multiple GPUs
    USE_MULTIPLE_GPUS = torch.cuda.device_count() > 1
    
    # List of device names, useful for logging or specific multi-device setups
    DEVICE_LIST = [f'cuda:{i}' for i in range(torch.cuda.device_count())] if USE_MULTIPLE_GPUS else ['cpu']

    # Number of GPUs available
    NUM_GPUS = torch.cuda.device_count()

    @staticmethod
    def print_device_info():
        # Print the device setup information
        if DeviceConfig.USE_MULTIPLE_GPUS:
            print(f"Using {DeviceConfig.NUM_GPUS} GPUs: {DeviceConfig.DEVICE_LIST}")
        else:
            print(f"Using device: {DeviceConfig.DEVICE}")

class SystemConfig:
    DISCORD_URL = "https://discord.com/api/webhooks/1159367662258892810/ay4nRvPFhN7qxYAJoa2lMKjZFTwljCvfPBHFs9bkK5amQ96QYCGblxvzgzmiJxnHVdMx"
    DISCORD_BOT_TOKEN = "MTMwMTc5NDM3NDIyNDU3NjU2Mw.GgJPik.UiOsilr7A-MGL9yAW8vA38Ll5iWjqFNiGy5dek"
    CHANNEL_ID = "1159367533481168907"
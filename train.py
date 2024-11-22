import torch
import torch.nn as nn
from settings import *
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import torch.optim as optim
from utils import KarenDataset
from datetime import datetime

from models.karenV2_1_intent_classifier import KarenIntentClassifier, KarenIntentClassifierSelfAttention, KarenIntentClassifierMultiHeadAttention

# Loading Training Tensors

class KarenTrainer:
    def __init__(self, model):

        # Training Parameters

        self.lr = TrainingConfig.LEARNING_RATE
        self.epochs = TrainingConfig.NUM_EPOCHS
        self.batch_size = TrainingConfig.BATCH_SIZE

        # Device
        self.device = DeviceConfig.DEVICE

        # Model Loss, Optimizer
        self.model = model.to(self.device)
        self.optimizer = optim.Adam(model.parameters(), lr=self.lr)
        self.criterion = nn.CrossEntropyLoss()

        self.accuracy = 0

    def create_tensor_dataset(self, X, y, shuffle=True) -> DataLoader:

        dataset = TensorDataset(X,y)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle)

        return dataloader
    
    def train(self, dataloader:DataLoader):

        for epoch in range(self.epochs):

            self.model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            
                # Use tqdm for progress bar
            with tqdm(dataloader, unit="batch") as tepoch:
                tepoch.set_description(f"Epoch {epoch+1}/{self.epochs}")

                for inputs, labels in tepoch:
                    inputs, labels = inputs.to(self.device), labels.to(self.device)
                    
                    # Zero the parameter gradients
                    self.optimizer.zero_grad()
                    
                    # Forward pass
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, labels)
                    
                    # Backward pass and optimization
                    loss.backward()  # Computes the gradients of the loss with respect to the model parameters
                    self.optimizer.step() # Updates the model’s parameters using the gradients that were computed during loss.backward()
                    
                    # Accumulate loss and accuracy
                    running_loss += loss.item()
                    _, predicted = torch.max(outputs, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()

                    # Update progress bar with current loss and accuracy
                    tepoch.set_postfix(loss=running_loss/total, accuracy=100*correct/total)

            print(f"Epoch {epoch+1}/{self.epochs}, Loss: {running_loss/total:.4f}, Accuracy: {100*correct/total:.2f}%")
            self.accuracy = int(100*correct/total)

    def save_model(self,model_name, model_type):

        """
        Saves a PyTorch model to the specified path.

        Parameters:
        model_name (str): The file name or path where the model will be saved.
        model (torch.nn.Module): The trained model to be saved.
        """

        model_name = f"{model_name}_acc{self.accuracy}"
        save_path = os.path.join(ModelConfig.MODEL_CHECKPOINT, f"{model_name}_{model_type}_{self.accuracy}.pth")

        # Check if the model file already exists
        if os.path.exists(save_path):
            print(f"Model with name {model_name}.pth already exists at {save_path}.")

        else:
            # Save the entire model
            torch.save(self.model.state_dict(), save_path)
            print(f"Model saved as {model_name}.pth")

def main():

    dataset = KarenDataset()

    trainer = KarenTrainer(model=KarenIntentClassifierMultiHeadAttention(vocab_size=dataset.index_count, embedding_dim=ModelConfig.EMBEDDING_DIM,hidden_size=ModelConfig.HIDDEN_SIZE,num_classes=ModelConfig.NUM_CLASSES, num_heads=5))

    X_train = torch.load("./datasets/tensor_dataset/X_train.pt")
    y_train = torch.load("./datasets/tensor_dataset/y_train.pt")

    dataloader = trainer.create_tensor_dataset(X_train,y_train)

    trainer.train(dataloader)
    trainer.save_model("first_model")

if __name__ == "__main__":
    main()

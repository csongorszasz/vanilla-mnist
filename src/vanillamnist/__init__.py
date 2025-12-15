"""
Network states: these alter the behavior of forward and backward passes in terms of what is being computed.

states:
-----------
1. count
    - traversing the network while counting free parameters
    - not computing anything
2. init
    - traversing the network while initializing the parameters (weights and biases)
3. inference
    - running input through the network
    - no computational graph maintained
4. train
    - running input through the network
    - a computaional graph is maintained
    - backpropagating the error
    - updating of weights
-----------
"""

from enum import Enum
from loguru import logger
from pathlib import Path
import json
import matplotlib.pyplot as plt

# saved models
MODELS_DIR = Path("models")
if not MODELS_DIR.exists():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = MODELS_DIR / "lenet1_20251214_074353_epochs23_batchSize1_learningRate0.030000_trainAccuracy0.954300_testAccuracy0.949500_avgLoss0.030158.pkl"

class State(Enum):
    COUNT = 0
    INIT = 1
    INFERENCE = 2
    TRAIN = 3

class NetworkStateManager:
    _state = State.COUNT
    
    @classmethod
    def set(cls, state: int):
        cls._state = state
        logger.info(f"network state set to: {state.name}")
    
    @classmethod
    def get(cls) -> int:
        return cls._state

class TrainingParameters:
    def __init__(self, n_epochs: int, batch_size: int, optimizer: str, learning_rate: float, shuffle: bool, prev_model_name: str = "N/A"):
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.shuffle = shuffle
        self.prev_model_name = prev_model_name

    def to_dict(self):
        return self.__dict__

    def save_json(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=4)

class TrainingMonitoring:
    def __init__(self):
        self.epoch = 0
        self.train_accuracy = []
        self.test_accuracy = []
        self.train_loss = []
        self.test_loss = []

    def add_epoch(self, train_acc, test_acc, train_loss, test_loss):
        self.epoch += 1
        self.train_accuracy.append(train_acc)
        self.test_accuracy.append(test_acc)
        self.train_loss.append(train_loss)
        self.test_loss.append(test_loss)

    def _create_plot(self):
        """Create the training progress plot."""
        epochs = list(range(1, self.epoch + 1))

        plt.figure(figsize=(12, 5))

        fig, ax1 = plt.subplots(figsize=(10, 6))
        
        # Plot accuracy on left y-axis
        ax1.set_xlabel('Epoch', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Accuracy (%)', color='tab:blue', fontsize=12, fontweight='bold')
        ax1.plot(epochs, self.train_accuracy, label='Train Accuracy', color='tab:blue', 
            linestyle='-', linewidth=2, marker='o', markersize=4, alpha=0.8)
        ax1.plot(epochs, self.test_accuracy, label='Test Accuracy', color='tab:cyan', 
            linestyle='-', linewidth=2, marker='s', markersize=4, alpha=0.8)
        ax1.tick_params(axis='y', labelcolor='tab:blue', labelsize=10)
        ax1.legend(loc='upper left', fontsize=10, framealpha=0.9)
        ax1.grid(True, alpha=0.3, linestyle='--')
        
        # Plot loss on right y-axis
        ax2 = ax1.twinx()
        ax2.set_ylabel('Loss', color='tab:red', fontsize=12, fontweight='bold')
        ax2.plot(epochs, self.train_loss, label='Train Loss', color='tab:red', 
            linestyle='--', linewidth=2, marker='^', markersize=4, alpha=0.8)
        ax2.plot(epochs, self.test_loss, label='Test Loss', color='tab:orange', 
            linestyle='--', linewidth=2, marker='v', markersize=4, alpha=0.8)
        ax2.tick_params(axis='y', labelcolor='tab:red', labelsize=10)
        ax2.legend(loc='upper right', fontsize=10, framealpha=0.9)
        
        plt.title('Training Monitoring')

    def save_plot(self, path):
        self._create_plot()
        plt.savefig(path)
        plt.close()

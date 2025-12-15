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
        self.current_epoch = 0
        self.epochs = []
        self.train_accuracy = []
        self.test_accuracy = []
        self.train_loss = []
        self.test_loss = []
        self.fig = None
        self.ax1 = None
        self.ax2 = None

    def add_subepoch(self, epoch_fraction, train_loss):
        self.epochs.append(self.current_epoch + epoch_fraction)
        self.train_loss.append(train_loss)
        self._update_plot(train_loss_only=True)

    def add_epoch(self, train_acc, test_acc, train_loss, test_loss):
        self.current_epoch += 1
        self.epochs.append(self.current_epoch)
        self.train_accuracy.append(train_acc)
        self.test_accuracy.append(test_acc)
        self.train_loss.append(train_loss)
        self.test_loss.append(test_loss)
        self._update_plot()

    def _update_plot(self, train_loss_only=False):
        """Update the training progress plot."""
        if train_loss_only:
            if self.fig is None:
                self.fig, self.ax1 = plt.subplots(figsize=(10, 6))
            
            self.ax1.clear()
            self.ax1.plot(range(1, len(self.train_loss) + 1), self.train_loss, 
                    label='Train Loss', color='tab:red', 
                    linestyle='-', linewidth=2, alpha=0.8)
            self.ax1.set_xlabel('Batch', fontsize=12, fontweight='bold')
            self.ax1.set_ylabel('Loss', fontsize=12, fontweight='bold')
            self.ax1.set_title('Training Loss Progress', fontsize=14, fontweight='bold')
            self.ax1.legend(loc='upper right', fontsize=10, framealpha=0.9)
            self.ax1.grid(True, alpha=0.3, linestyle='--')
        else:
            if self.fig is None:
                self.fig, self.ax1 = plt.subplots(figsize=(10, 6))
                self.ax2 = self.ax1.twinx()
            
            self.ax1.clear()
            self.ax2.clear()
            
            # Plot accuracy on left y-axis
            self.ax1.set_xlabel('Epoch', fontsize=12, fontweight='bold')
            self.ax1.set_ylabel('Accuracy (%)', color='tab:blue', fontsize=12, fontweight='bold')
            self.ax1.plot(self.epochs, self.train_accuracy, label='Train Accuracy', color='tab:blue', 
                linestyle='-', linewidth=2, marker='o', markersize=4, alpha=0.8)
            self.ax1.plot(self.epochs, self.test_accuracy, label='Test Accuracy', color='tab:cyan', 
                linestyle='-', linewidth=2, marker='s', markersize=4, alpha=0.8)
            self.ax1.tick_params(axis='y', labelcolor='tab:blue', labelsize=10)
            self.ax1.legend(loc='upper left', fontsize=10, framealpha=0.9)
            self.ax1.grid(True, alpha=0.3, linestyle='--')
            
            # Plot loss on right y-axis
            self.ax2.set_ylabel('Loss', color='tab:red', fontsize=12, fontweight='bold')
            self.ax2.plot(self.epochs, self.train_loss, label='Train Loss', color='tab:red', 
                linestyle='--', linewidth=2, marker='^', markersize=4, alpha=0.8)
            self.ax2.plot(self.epochs, self.test_loss, label='Test Loss', color='tab:orange', 
                linestyle='--', linewidth=2, marker='v', markersize=4, alpha=0.8)
            self.ax2.tick_params(axis='y', labelcolor='tab:red', labelsize=10)
            self.ax2.legend(loc='upper right', fontsize=10, framealpha=0.9)
            
            self.fig.suptitle('Training Monitoring', fontsize=14, fontweight='bold')

    def save_plot(self, path):
        self.fig.savefig(path)

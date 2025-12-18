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
import numpy as np

# reproducibility
np.random.seed(42)

# saved models
MODELS_DIR = Path("models")
if not MODELS_DIR.exists():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = MODELS_DIR / "20251216_232200/lenet1_20251216_232200_epochs13_trainAccuracy0.981000_trainAvgLoss0.013827_testAccuracy0.971000_testAvgLoss0.019926.pkl"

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
    def __init__(self, frequent_monitor):
        self.frequent_monitor = frequent_monitor

        self.current_epoch = 0
        self.epochs = []
        self.epoch_indices = []  # For accuracy plots (full epochs only)
        self.train_accuracy = []
        self.test_accuracy = []
        self.train_loss = []
        self.test_loss = []
        
        # Two separate figures
        self.fig_loss = None
        self.ax_loss = None
        self.fig_metrics = None
        self.ax_metrics1 = None
        self.ax_metrics2 = None

    def add_subepoch(self, epoch_fraction, train_loss):
        self.epochs.append(self.current_epoch + epoch_fraction)
        self.train_loss.append(train_loss)
        self._update_loss_plot()

    def add_epoch(self, train_acc, test_acc, train_loss, test_loss):
        self.current_epoch += 1
        self.epochs.append(self.current_epoch)
        self.epoch_indices.append(self.current_epoch)
        self.train_accuracy.append(train_acc)
        self.test_accuracy.append(test_acc)
        self.train_loss.append(train_loss)
        self.test_loss.append(test_loss)
        self._update_loss_plot()
        self._update_metrics_plot()

    def _update_loss_plot(self):
        """Update the subepoch training loss plot."""
        if self.frequent_monitor is False:
            return

        if self.fig_loss is None:
            plt.ion()  # Enable interactive mode
            self.fig_loss, self.ax_loss = plt.subplots(figsize=(10, 6))
            self.ax_loss.set_xlabel('Epoch')
            self.ax_loss.set_ylabel('Loss')
            self.ax_loss.set_title('Training Loss (frequently updated)')
            self.ax_loss.grid(True, alpha=0.3)
        
        self.ax_loss.clear()
        self.ax_loss.plot(self.epochs, self.train_loss, 'b-', linewidth=1, label='Train Loss')
        self.ax_loss.set_xlabel('Epoch')
        self.ax_loss.set_ylabel('Loss')
        self.ax_loss.set_title('Training Loss (frequently updated)')
        self.ax_loss.legend()
        self.ax_loss.grid(True, alpha=0.3)
        
        self.fig_loss.canvas.draw()
        self.fig_loss.canvas.flush_events()
        plt.pause(0.01)

    def _update_metrics_plot(self):
        """Update the epoch-level metrics plot (accuracy and loss)."""
        if self.fig_metrics is None:
            plt.ion()  # Enable interactive mode
            self.fig_metrics, (self.ax_metrics1, self.ax_metrics2) = plt.subplots(2, 1, figsize=(10, 10))
        
        # Accuracy subplot
        self.ax_metrics1.clear()
        self.ax_metrics1.plot(self.epoch_indices, self.train_accuracy, 'g-o', label='Train Accuracy', markersize=4)
        self.ax_metrics1.plot(self.epoch_indices, self.test_accuracy, 'r-s', label='Test Accuracy', markersize=4)
        self.ax_metrics1.set_xlabel('Epoch')
        self.ax_metrics1.set_ylabel('Accuracy')
        self.ax_metrics1.set_title('Training and Test Accuracy')
        self.ax_metrics1.legend()
        self.ax_metrics1.grid(True, alpha=0.3)
        
        # Loss subplot
        self.ax_metrics2.clear()
        self.ax_metrics2.plot(self.epoch_indices, [self.train_loss[i] for i in range(len(self.epoch_indices))], 
                             'b-o', label='Train Loss', markersize=4)
        self.ax_metrics2.plot(self.epoch_indices, self.test_loss, 'c-s', label='Test Loss', markersize=4)
        self.ax_metrics2.set_xlabel('Epoch')
        self.ax_metrics2.set_ylabel('Loss')
        self.ax_metrics2.set_title('Training and Test Loss')
        self.ax_metrics2.legend()
        self.ax_metrics2.grid(True, alpha=0.3)
        
        self.fig_metrics.tight_layout()
        self.fig_metrics.canvas.draw()
        self.fig_metrics.canvas.flush_events()
        plt.pause(0.01)
        
    def save_plot(self, path):
        # Save both plots
        if self.fig_loss is not None:
            loss_path = Path(path).parent / (Path(path).stem + '_loss' + Path(path).suffix)
            self.fig_loss.savefig(loss_path)
        if self.fig_metrics is not None:
            metrics_path = Path(path).parent / (Path(path).stem + '_metrics' + Path(path).suffix)
            self.fig_metrics.savefig(metrics_path)

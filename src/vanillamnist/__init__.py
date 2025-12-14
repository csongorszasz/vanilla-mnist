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

# saved models
MODELS_DIR = Path("models")
if not MODELS_DIR.exists():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = MODELS_DIR / "lenet1_20251214_074353_epochs23_batchSize1_learningRate0.030000_trainAccuracy0.954300_testAccuracy0.949500_avgLoss0.030158.pkl"
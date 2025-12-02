import numpy as np
from abc import ABC, abstractmethod
from loguru import logger

class Loss(ABC):
    @abstractmethod
    def eval(self, prediction, grount_truth):
        """
        Args:
            prediction (ndarray): Predicted output.
            ground_truth (ndarray): True labels.
        """
        pass

    @abstractmethod
    def grad(self, prediction, ground_truth):
        """Returns the gradient of the loss."""
        pass

    def __str__(self):
        return self.__class__.__name__

class MeanSquaredError(Loss):
    def eval(self, prediction, grount_truth):
        return np.mean((prediction - grount_truth) ** 2)

    def grad(self, prediction, ground_truth):
        logger.debug(f"prediction.shape={prediction.shape}  ground_truth.shape={ground_truth.shape}")
        return 2 * (prediction - ground_truth) / prediction.shape[0]


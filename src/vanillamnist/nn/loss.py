import numpy as np
from abc import ABC, abstractmethod

class Loss(ABC):
    @abstractmethod
    def eval(self, prediction, grount_truth):
        """
        Args:
            prediction (ndarray): Predicted output.
            ground_truth (ndarray): True labels.
        """
        pass

    def __str__(self):
        return self.__class__.__name__

class MeanSquaredError(Loss):
    def eval(self, prediction, grount_truth):
        return np.mean((grount_truth - prediction) ** 2)

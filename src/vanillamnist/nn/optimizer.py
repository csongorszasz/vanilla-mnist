import numpy as np
from abc import ABC, abstractmethod

class Optimizer(ABC):
    @abstractmethod
    def update(self, parameters, gradients):
        """Update network parameters using gradients.
        
        Args:
            parameters (ndarray)
            gradients (ndarray)
        
        Returns:
            ndarray: Updated parameters.
        """
        pass

    def __str__(self):
        return self.__class__.__name__

class StochasticGradientDescent(Optimizer):
    def __init__(self, learning_rate):
        self.learning_rate = learning_rate

    def update(self, parameters, gradients):
        return parameters - self.learning_rate * gradients.reshape(parameters.shape)

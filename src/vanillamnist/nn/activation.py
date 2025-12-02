import numpy as np
from abc import ABC, abstractmethod
from vanillamnist import NetworkStateManager, State
from loguru import logger

class Activation(ABC):
    def apply(self, x):
        """Applies the activation function on input x.
        
        Args:
            x (ndarray): Input tensor.

        Returns:
            ndarray: Computed activation.
        """
        if NetworkStateManager.get() == State.COUNT or NetworkStateManager.get() == State.INIT:
            return x
        return self._apply(x)

    @abstractmethod
    def _apply(self, x):
        pass

    @abstractmethod
    def grad(self, x):
        """Returns the gradient of the activation function at input x."""
        pass
    

class TanH(Activation):
    """Scaled hyperbolic tangent activation function.
    
    Attributes:
        A (float): Amplitude of the function.
        S (float): Slope of the function at the origin.
    """

    def __init__(self, A, S):
        self.A = A
        self.S = S

    def _apply(self, x):
        Sx = self.S * x
        exp_Sx = np.exp(Sx)
        exp_neg_Sx = np.exp(-Sx)
        return self.A * (exp_Sx - exp_neg_Sx) / (exp_Sx + exp_neg_Sx)

    def grad(self, x):
        Sx = self.S * x
        exp_Sx = np.exp(Sx)
        exp_neg_Sx = np.exp(-Sx)
        out = self.A * (1 - ((exp_Sx - exp_neg_Sx) / (exp_Sx + exp_neg_Sx))**2) * self.S
        logger.debug(f"input.shape={x.shape}  grad.shape={out.shape}")
        return out


class Sigmoid(Activation):
    """Sigmoid activation function."""

    def _apply(self, x):
        return 1 / (1 + np.exp(-x))

    def grad(self, x):
        sigmoid_x = self._apply(x)
        out = sigmoid_x * (1 - sigmoid_x)
        logger.debug(f"input.shape={x.shape}  grad.shape={out.shape}")
        return out

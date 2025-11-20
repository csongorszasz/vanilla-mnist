import numpy as np
from abc import ABC, abstractmethod


class Activation:
    @abstractmethod
    def apply(self, x):
        """Applies the activation function on input x.
        
        Args:
            x (ndarray): Input tensor.

        Returns:
            ndarray: Computed activation.
        """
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

    def apply(self, x):
        Sx = self.S * x
        exp_Sx = np.exp(Sx)
        exp_neg_Sx = np.exp(-Sx)
        return self.A * (exp_Sx - exp_neg_Sx) / (exp_Sx + exp_neg_Sx)

class Sigmoid(Activation):
    """Sigmoid activation function."""

    def apply(self, x):
        return 1 / (1 + np.exp(-x))
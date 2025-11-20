from loguru import logger
from abc import ABC, abstractmethod

class Module(ABC):
    """Base class for neural network modules (groups of neurons)."""

    @abstractmethod
    def forward(self, x):
        """Forward step.

        Args:
            x (ndarray): Input tensor.

        Returns:
            ndarray: Raw computed output (no activation function applied).
        """
        logger.trace(f"forward step | input_shape={x.shape}")

    @abstractmethod
    def backward(self, gradient):
        """Backward step.
        
        TODO

        """
        logger.trace(f"backward step | gradient={gradient}")

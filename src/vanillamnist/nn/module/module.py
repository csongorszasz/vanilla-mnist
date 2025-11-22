from loguru import logger
from abc import ABC, abstractmethod
from vanillamnist import NetworkStateManager, State
from typing import Tuple

class Module(ABC):
    """
    Base class for neural network modules (groups of neurons).
    
    Note:
        Subclass must call super().__init__() in its constructor!
    """

    def __init__(self):
        self.weights = None
        self.bias = None
        
        self.forward_actions = {
            State.COUNT: self._forward_count,
            State.INIT: self._forward_init,
            State.INFERENCE: self._forward_inference,
            State.TRAIN: self._forward_train
        }

        self.backward_actions = ...

    def forward(self, x):
        """Forward step. 
        
        Behavior depends on the current network state.
        """
        action = self.forward_actions[NetworkStateManager.get()]
        logger.debug(f"state={NetworkStateManager.get().name}  action={action.__name__}  input_type={type(x)}")
        return action(x)

    @abstractmethod
    def _forward_count(self, x) -> Tuple[Tuple, int]:
        """Forward step in COUNT state.

        Args:
            x (tuple): Input tensor shape.

        Returns:
            tuple: Output tensor shape.
            int: Number of free parameters in this module.
        """
        pass

    @abstractmethod
    def _forward_init(self, x):
        """Forward step in INIT state.

        Initializes weights and biases.

        Args:
            x (tuple): Input tensor shape.
        
        Returns:
            tuple: Output tensor shape.
        """
        pass

    @abstractmethod
    def _forward_inference(self, x):
        """Forward step in INFERENCE state.

        Args:
            x (ndarray): Input tensor.

        Returns:
            ndarray: Output tensor.
        """
        pass

    @abstractmethod
    def _forward_train(self, x):
        """Forward step in TRAIN state.

        Args:
            x (ndarray): Input tensor.

        Returns:
            ndarray: Output tensor.
        """
        pass

    @abstractmethod
    def backward(self, gradient):
        """Backward step.
        
        TODO

        """
        pass
from loguru import logger
from abc import ABC, abstractmethod
from vanillamnist import NetworkStateManager, State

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
        """Execute forward propagation through the module.
        
        This method dispatches to different forward implementations based on the
        current network state:
        
        - COUNT: See :meth:`_forward_count`
        - INIT: See :meth:`_forward_init`
        - INFERENCE: See :meth:`_forward_inference`
        - TRAIN: See :meth:`_forward_train`
        
        Args:
            x: Input data (type varies by state, see state-specific methods above)
        
        Returns:
            Output data (type varies by state, see state-specific methods above)
        """
        action = self.forward_actions[NetworkStateManager.get()]
        input_log_str = f"input={x if isinstance(x, tuple) else 'ndarray(shape=' + str(x.shape) + ')'}"
        logger.debug(f"state={NetworkStateManager.get().name}  class={self.__repr__()}  action={action.__name__}  {input_log_str}")
        return action(x)

    @abstractmethod
    def _forward_count(self, x):
        """Forward step in COUNT state.

        Args:
            x (tuple): Input tensor shape.

        Returns:
            tuple:
                - tuple: Output tensor shape.
                - int: Number of free parameters in this module.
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

    def backward(self, gradient):
        """Backward step.
        
        TODO

        """
        pass

    @abstractmethod
    def fan_in(self):
        """Returns the number of inputs to a unit (fan-in)."""
        pass

    @abstractmethod
    def output_shape_from_input(self, x):
        pass
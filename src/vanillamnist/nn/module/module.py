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

        self.grad_weights = None
        self.grad_bias = None
        
        self.forward_actions = {
            State.COUNT: self._forward_count,
            State.INIT: self._forward_init,
            State.INFERENCE: self._forward_inference,
            State.TRAIN: self._forward_train
        }

    def forward(self, x, y=None):
        """Execute forward propagation through the module.
        
        This method dispatches to different forward implementations based on the
        current network state:
        
        - COUNT: See :meth:`_forward_count`
        - INIT: See :meth:`_forward_init`
        - INFERENCE: See :meth:`_forward_inference`
        - TRAIN: See :meth:`_forward_train`
        
        Args:
            x: Input data (type varies by state, see state-specific methods above)
            y: Optional target data
        
        Returns:
            Output data (type varies by state, see state-specific methods above)
        """
        action = self.forward_actions[NetworkStateManager.get()]
        input_log_str = f"input={x if isinstance(x, tuple) else 'ndarray(shape=' + str(x.shape) + ')'}"
        logger.debug(f"state={NetworkStateManager.get().name}  class={self.__repr__()}  action={action.__name__}  {input_log_str}")
        return action(x, y)

    @abstractmethod
    def _forward_count(self, x, y=None):
        """Forward step in COUNT state.

        Args:
            x (tuple): Input tensor shape.
            y: ignored.

        Returns:
            tuple:
                - tuple: Output tensor shape.
                - int: Number of free parameters in this module.
        """
        pass

    @abstractmethod
    def _forward_init(self, x, y=None):
        """Forward step in INIT state.

        Initializes weights and biases.

        Args:
            x (tuple): Input tensor shape.
            y: ignored.
        
        Returns:
            tuple: Output tensor shape.
        """
        pass

    @abstractmethod
    def _forward_inference(self, x, y=None):
        """Forward step in INFERENCE state.

        Args:
            x (ndarray): Input tensor.
            y: ignored.

        Returns:
            ndarray: Output tensor.
        """
        pass

    @abstractmethod
    def _forward_train(self, x, y=None):
        """Forward step in TRAIN state.

        Saves layer outputs as instance attributes for use in backpropagation.
        Computes loss against grount truth label or tensor.

        Args:
            x (ndarray): Input tensor.
            y (ndarray, optional): Target tensor.

        Returns:
            tuple:
                - ndarray: Output tensor.
                - float: Loss value.
                - float: Loss gradient w.r.t. output tensor.
        """
        pass

    def backward(self, gradient):
        """Backward step.
        
        Args:
            gradient (ndarray): Backpropagated gradient from the next layer.

        Returns:
            ndarray: Gradients of the output neurons of this module with respect to their input.
        """
        x_log_str = f"x(input)=ndarray(shape={self.x.shape})" if hasattr(self, 'x') else ''
        logger.debug(f"state={NetworkStateManager.get().name}  class={self.__repr__()}  gradient=ndarray(shape={gradient.shape})  {x_log_str}")
        return self._backward(gradient)

    @abstractmethod
    def _backward(self, gradient):
        pass

    @abstractmethod
    def update(self, optimizer_):
        """Updates the weights and biases using the computed gradients.
        
        Args:
            optimizer_ (Optimizer): Optimizer instance to use for the parameter updating strategy.
        """
        pass

    @abstractmethod
    def fan_in(self):
        """Returns the number of inputs to a unit (fan-in)."""
        pass

    @abstractmethod
    def output_shape_from_raw_input(self, x):
        pass
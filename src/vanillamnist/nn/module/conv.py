from loguru import logger
from .module import Module
import numpy as np

class Conv(Module):
    """Convolutional layer with a 2D convolution kernel.
    
    Attributes:
        kernel_width (int): Width of the convolution kernel.
        kernel_height (int): Height of the convolution kernel.
        input_channels (int): Number of input channels (e.g., 1 for grayscale, 3 for RGB).
        output_channels (int): Number of output channels (feature maps).
        padding (int): Number of pixels of padding added on each side around the input.
        padding_value (float): Value used for padding.
        stride (int): Stride size.
        input_indices (list, optional): Indices of input feature maps to connect to. If None, connect to all input channels.
    """

    def __init__(self, kernel_width, kernel_height, input_channels, output_channels, padding=0, padding_value=0.0, stride=1, input_indices=None):
        super().__init__()
        self.kernel_width = kernel_width
        self.kernel_height = kernel_height
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.padding = padding
        self.padding_value = padding_value
        self.stride = stride
        self.input_indices = input_indices

        if self.input_indices is not None and len(self.input_indices) != self.input_channels:
            raise ValueError(
                f"Length of input_indices ({len(self.input_indices)}) must match "
                f"input_channels ({self.input_channels})"
            )

    def __repr__(self):
        return f"Conv(kernel=({self.kernel_width}x{self.kernel_height}), in_ch={self.input_channels}, out_ch={self.output_channels}, pad={self.padding}, stride={self.stride})"

    def _forward_count(self, x):
        out_shape = (
            (x[1] - self.kernel_width + 1 + 2*self.padding) / self.stride,
            (x[0] - self.kernel_width + 1 + 2*self.padding) / self.stride, 
            self.output_channels
        )
        biases = 1
        for dim in out_shape:
            biases *= dim
        num_params = self.kernel_width * self.kernel_height * self.input_channels * self.output_channels + biases
        return out_shape, num_params

    def _forward_init(self, x):
        a = -2.4 / self.fan_in()
        b = 2.4 / self.fan_in()
        sample = np.random.random_sample((self.kernel_width, self.kernel_height, self.input_channels, self.output_channels))
        self.weights = a + sample * (b-a)
        self.bias = np.zeros((self.output_channels,), dtype=np.float32)
        out_shape = (
            (x[1] - self.kernel_width + 1 + 2*self.padding) / self.stride,
            (x[0] - self.kernel_width + 1 + 2*self.padding) / self.stride, 
            self.output_channels
        )
        return out_shape

    def _forward_inference(self, x):
        raise NotImplementedError
        if self.padding > 0:
            # pad out the input matrices with padding_value
            ...

    def _forward_train(self, x):
        raise NotImplementedError

    def fan_in(self):
        return self.kernel_width * self.kernel_height * self.input_channels


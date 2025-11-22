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
        padding_value (int): Value used for padding.
        stride (int): Stride size.
    """

    def __init__(self, kernel_width, kernel_height, input_channels, output_channels, padding=0, padding_value=0, stride=1):
        super().__init__()
        self.kernel_width = kernel_width
        self.kernel_height = kernel_height
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.padding = padding
        self.stride = stride

    def _forward_count(self, x):
        out_shape = (
            (x[1] - self.kernel_width + 1 + 2*self.padding) / self.stride,
            (x[0] - self.kernel_width + 1 + 2*self.padding) / self.stride, 
            self.output_channels
        )
        num_params = self.kernel_width * self.kernel_height * self.input_channels * self.output_channels + self.output_channels 
        return out_shape, num_params

    def _forward_init(self, x):
        raise NotImplementedError
        # self.weights = np.zeros((kernel_width, kernel_height), dtype=np.float32)
        # self.bias = np.zeros((1))

    def _forward_inference(self, x):
        raise NotImplementedError
        if self.padding > 0:
            # pad out the input matrices with padding_value
            ...

    def _forward_train(self, x):
        raise NotImplementedError

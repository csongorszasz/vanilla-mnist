from loguru import logger
from .module import Module
import numpy as np

class Conv(Module):
    """Convolutional layer."""

    def __init__(self, kernel_width, kernel_height, input_channels, output_channels, padding=0, padding_value=0, stride=1):
        self.kernel_width = kernel_width
        self.kernel_height = kernel_height
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        super().forward(x)
        raise NotImplementedError

        if self.padding > 0:
            # pad out the input matrices with padding_value
            ...

    def backward(self, gradient):
        super().backward(gradient)
        pass
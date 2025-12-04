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

        if input_indices is not None and len(input_indices) != self.input_channels:
            raise ValueError(
                f"Length of input_indices ({len(input_indices)}) must match "
                f"input_channels ({self.input_channels})"
            )
        self.input_indices = input_indices or list(range(self.input_channels))

    def __repr__(self):
        return f"Conv(kernel=({self.kernel_width}x{self.kernel_height}), in_ch={self.input_channels}, out_ch={self.output_channels}, pad={self.padding}, stride={self.stride})"

    def _forward_count(self, x, y=None):
        out_shape = self.output_shape_from_raw_input(x)
        biases = 1
        for dim in out_shape:
            biases *= dim
        num_params = self.kernel_width * self.kernel_height * self.input_channels * self.output_channels + biases
        return out_shape, num_params

    def _forward_init(self, x, y=None):
        a = -2.4 / self.fan_in()
        b = 2.4 / self.fan_in()
        sample = np.random.random_sample((self.kernel_width, self.kernel_height, self.input_channels, self.output_channels))
        self.weights = a + sample * (b-a)
        self.bias = np.zeros((self.output_channels,))
        logger.debug(f"weights_shape={self.weights.shape}, bias_shape={self.bias.shape}")
        return self.output_shape_from_raw_input(x)

    def _do_padding(self, x):
        if self.padding > 0:
            padded = np.zeros((x.shape[0] + 2*self.padding, x.shape[1] + 2*self.padding, x.shape[2])) + self.padding_value
            padded[self.padding:-self.padding, self.padding:-self.padding, :] = x
            return padded
        return x

    def _compute_output(self, x):
        out = np.zeros(self.output_shape_from_padded_input(x))
        logger.debug(f"out_shape={out.shape}")
        for channel_out in range(out.shape[2]):
            for channel_in_counter, channel_in_index in enumerate(self.input_indices):
                kernel = self.weights[:, :, channel_in_counter, channel_out]
                # slide the kernel over the input
                for i in range(0, x.shape[0] - self.kernel_height + 1, self.stride):
                    for j in range(0, x.shape[1] - self.kernel_width + 1, self.stride):
                        # accumulation: 2D cross-correlation between input patch and kernel
                        out[i//self.stride, j//self.stride, channel_out] += (x[i:i+self.kernel_height, j:j+self.kernel_width, channel_in_index] * kernel).sum()
            out[:, :, channel_out] += self.bias[channel_out]
                
        return out

    def _forward_inference(self, x, y=None):      
        x = self._do_padding(x)
        return self._compute_output(x)

    def _forward_train(self, x, y=None):
        self.x = self._do_padding(x)
        return self._compute_output(self.x)

    def _backward(self, gradient):
        grad_in = np.zeros(self.x.shape) # gradient of loss w.r.t the input
        self.grad_weights = np.zeros_like(self.weights)
        self.grad_bias = np.zeros_like(self.bias)
        for channel_out in range(self.output_channels):
            for channel_in_counter, channel_in_index in enumerate(self.input_indices):
                for i in range(0, self.x.shape[0] - self.kernel_height + 1, self.stride):
                    for j in range(0, self.x.shape[1] - self.kernel_width + 1, self.stride):
                        grad_in[i:i+self.kernel_height, j:j+self.kernel_width, channel_in_index] += gradient[i//self.stride, j//self.stride, channel_out] * self.weights[:, :, channel_in_counter, channel_out]
                        self.grad_weights[:, :, channel_in_counter, channel_out] += gradient[i//self.stride, j//self.stride, channel_out] * self.x[i:i+self.kernel_height, j:j+self.kernel_width, channel_in_index]
            self.grad_bias[channel_out] += gradient[:, :, channel_out].sum()                
        logger.debug(f"grad_in.shape={grad_in.shape}, grad_weights.shape={self.grad_weights.shape}, grad_bias.shape={self.grad_bias.shape}")
        return self.without_padding(grad_in)
                        
    def update(self, optimizer_):
        self.weights = optimizer_.update(self.weights, self.grad_weights)
        self.bias = optimizer_.update(self.bias, self.grad_bias)
    
    def fan_in(self):
        return self.kernel_width * self.kernel_height * self.input_channels

    def output_shape_from_raw_input(self, x):
        input_shape = x if isinstance(x, tuple) else x.shape
        return (
            (input_shape[1] - self.kernel_width + 1 + 2*self.padding) // self.stride,
            (input_shape[0] - self.kernel_width + 1 + 2*self.padding) // self.stride, 
            self.output_channels
        )
    
    def output_shape_from_padded_input(self, x):
        input_shape = x if isinstance(x, tuple) else x.shape
        return (
            (input_shape[1] - self.kernel_width + 1) // self.stride,
            (input_shape[0] - self.kernel_width + 1) // self.stride, 
            self.output_channels
        )
    
    def shape_without_padding(self, x):
        return (
            x.shape[0] - 2*self.padding,
            x.shape[1] - 2*self.padding,
            x.shape[2]
        )

    def without_padding(self, x):
        if self.padding > 0:
            return x[self.padding:-self.padding, self.padding:-self.padding, :]
        return x
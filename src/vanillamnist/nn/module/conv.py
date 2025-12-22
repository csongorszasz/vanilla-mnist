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
        out_shape = self.output_shape_from_raw_input(x)
        a = -2.4 / self.fan_in() ** 0.5
        b = 2.4 / self.fan_in() ** 0.5
        sample = np.random.random_sample((self.kernel_width, self.kernel_height, self.input_channels, self.output_channels))
        self.weights = a + sample * (b-a)
        self.bias = np.zeros(out_shape)
        logger.debug(f"weights_shape={self.weights.shape}, bias_shape={self.bias.shape}")
        return out_shape

    def _do_padding(self, x):
        if self.padding > 0:
            padded = np.zeros((x.shape[0] + 2*self.padding, x.shape[1] + 2*self.padding, x.shape[2])) + self.padding_value
            padded[self.padding:-self.padding, self.padding:-self.padding, :] = x
            return padded
        return x

    def _compute_output(self, x):
        self.cols = self._im2col(x)
        logger.debug(f"cols_shape={self.cols.shape}")
        weights = self.weights.reshape(-1, self.output_channels)
        out = weights.T @ self.cols # feature maps as (out_ch x num_patches)
        out_h, out_w, _ = self.output_shape_from_padded_input(x)
        out = out.reshape(self.output_channels, out_h, out_w).transpose(1, 2, 0)  # (out_h x out_w x out_ch)
        out += self.bias
        return out
        
    def _im2col(self, x):
        """Convert image tensor to column vectors of patches.
        
        Args:
            x (np.ndarray): Input image tensor.

        Returns:
            cols (np.ndarray): 2D array where each column is a flattened patch of shape (kernel_height * kernel_width * input_channels, num_patches).
        """
        x_h, x_w, _ = x.shape
        out_h, out_w, _ = self.output_shape_from_padded_input(x)
        num_patches = out_h * out_w
        cols = np.zeros((self.kernel_height * self.kernel_width * self.input_channels, num_patches))
        logger.debug(f"x_h={x_h}, x_w={x_w}, out_h={out_h}, out_w={out_w}, num_patches={num_patches}")
        col_idx = 0
        for i in range(0, x_h - self.kernel_height + 1, self.stride):
            for j in range(0, x_w - self.kernel_width + 1, self.stride):
                patch = x[i:i+self.kernel_height, j:j+self.kernel_width, self.input_indices]
                cols[:, col_idx] = patch.ravel()
                col_idx += 1
        return cols
    
    def _col2im(self, cols, im_h, im_w, accumulate=False):
        """Convert column vectors of patches back to image tensor.
        
        Args:
            cols (np.ndarray): 2D array where each column is a flattened patch of shape (kernel_height * kernel_width * input_channels, num_patches).
            im_h (int): Height of the output image.
            im_w (int): Width of the output image.
            accumulate (bool): If True, accumulate overlapping regions; otherwise, overwrite.
        
        Returns:
            img (np.ndarray): Reconstructed image tensor.
        """
        num_patches = cols.shape[1]
        out_h = int(num_patches ** 0.5)
        out_w = int(num_patches ** 0.5)
        if accumulate:
            im = np.zeros((im_h, im_w, self.input_channels))
            logger.debug(f"num_patches={num_patches}, out_h={out_h}, out_w={out_w}, im_h={im_h}, im_w={im_w}")
            col_idx = 0
            for i in range(out_h):
                for j in range(out_w):
                    patch = cols[:, col_idx].reshape(self.kernel_height, self.kernel_width, self.input_channels)
                    im[i*self.stride:i*self.stride+self.kernel_height, j*self.stride:j*self.stride+self.kernel_width, :] += patch
                    col_idx += 1
        else:
            im = np.full((im_h, im_w, self.input_channels), np.inf)
            logger.debug(f"num_patches={num_patches}, out_h={out_h}, out_w={out_w}, im_h={im_h}, im_w={im_w}")
            col_idx = 0
            for i in range(out_h):
                for j in range(out_w):
                    patch = cols[:, col_idx].reshape(self.kernel_height, self.kernel_width, self.input_channels)
                    im[i*self.stride:i*self.stride+self.kernel_height, j*self.stride:j*self.stride+self.kernel_width, :] = patch
                    col_idx += 1
        return im
    

    def _forward_inference(self, x, y=None):      
        x = self._do_padding(x)
        return self._compute_output(x)

    def _forward_train(self, x, y=None):
        self.x = self._do_padding(x)
        return self._compute_output(self.x)

    def _backward(self, gradient):
        grad_in = self.weights.reshape(-1, self.output_channels) @ gradient.reshape(-1, self.output_channels).T # (k_h * k_w * in_ch, num_patches)
        grad_in = self._col2im(grad_in, self.x.shape[0], self.x.shape[1], accumulate=True)
        tmp = np.zeros_like(self.x)
        tmp[:, :, self.input_indices] = grad_in
        grad_in = tmp
        assert grad_in.shape == self.x.shape, f"grad_in:{grad_in.shape}, self.x:{self.x.shape}"
        self.grad_weights = gradient.reshape(-1, self.output_channels).T @ self.cols.T # (out_ch, k_h * k_w * in_ch)
        self.grad_weights = self.grad_weights.T.reshape(self.weights.shape)
        self.grad_bias = gradient
        return self.without_padding(grad_in)

    def update(self, optimizer_):
        self.weights = optimizer_.update(self.weights, self.grad_weights)
        self.bias = optimizer_.update(self.bias, self.grad_bias)
    
    def fan_in(self):
        return self.kernel_width * self.kernel_height * self.input_channels

    def output_shape_from_raw_input(self, x):
        input_shape = x if isinstance(x, tuple) else x.shape
        return (
            int((input_shape[0] + 2*self.padding - self.kernel_height) / self.stride + 1),
            int((input_shape[1] + 2*self.padding - self.kernel_width) / self.stride + 1),
            self.output_channels
        )
    
    def output_shape_from_padded_input(self, x):
        input_shape = x if isinstance(x, tuple) else x.shape
        return (
            int((input_shape[0] - self.kernel_height) / self.stride + 1),
            int((input_shape[1] - self.kernel_width) / self.stride + 1),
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
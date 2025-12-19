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
        sample = np.random.random_sample((self.kernel_width, self.kernel_height, self.output_channels))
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

    def _im2col(self, x):
        """Convert image to column matrix for efficient convolution via matrix multiplication.
        
        Args:
            x: Input tensor of shape (H, W, C)
            
        Returns:
            Column matrix of shape (kernel_h * kernel_w * input_channels, num_patches)
            where num_patches = out_h * out_w
        """
        H, W, C = x.shape
        out_h = (H - self.kernel_height) // self.stride + 1
        out_w = (W - self.kernel_width) // self.stride + 1
        
        # Preallocate the column matrix
        cols = np.zeros((self.kernel_height * self.kernel_width * len(self.input_indices), out_h * out_w))
        
        col_idx = 0
        for i in range(0, H - self.kernel_height + 1, self.stride):
            for j in range(0, W - self.kernel_width + 1, self.stride):
                # Extract patch for all input_indices channels
                patch = x[i:i+self.kernel_height, j:j+self.kernel_width, self.input_indices]
                # Flatten and store
                cols[:, col_idx] = patch.ravel()
                col_idx += 1
        
        return cols

    def _col2im(self, cols, x_shape):
        """Convert column matrix back to image format for backward pass.
        
        Args:
            cols: Column matrix of shape (kernel_h * kernel_w * input_channels, num_patches)
            x_shape: Original input shape (H, W, C)
            
        Returns:
            Gradient w.r.t. input of shape (H, W, C)
        """
        H, W, C = x_shape
        out_h = (H - self.kernel_height) // self.stride + 1
        out_w = (W - self.kernel_width) // self.stride + 1
        
        grad_x = np.zeros(x_shape)
        col_idx = 0
        
        for i in range(0, H - self.kernel_height + 1, self.stride):
            for j in range(0, W - self.kernel_width + 1, self.stride):
                # Reshape column back to patch
                patch = cols[:, col_idx].reshape(self.kernel_height, self.kernel_width, len(self.input_indices))
                # Add to gradient (accumulate for overlapping regions)
                for idx, channel_in_index in enumerate(self.input_indices):
                    grad_x[i:i+self.kernel_height, j:j+self.kernel_width, channel_in_index] += patch[:, :, idx]
                col_idx += 1
        
        return grad_x

    def _compute_output(self, x):
        """Compute output using optimized im2col approach."""
        out_h, out_w, _ = self.output_shape_from_padded_input(x)
        
        # Convert input to column matrix
        cols = self._im2col(x)  # Shape: (k_h * k_w * in_ch, num_patches)
        
        # Reshape weights for matrix multiplication
        # weights shape: (k_h, k_w, out_ch) -> (k_h * k_w * in_ch, out_ch)
        w_row = self.weights.reshape(-1, self.output_channels)  # (k_h * k_w, out_ch)
        
        # For sparse connectivity, we need to tile weights appropriately
        if len(self.input_indices) < x.shape[2]:
            # Expand weights to match input_indices
            w_row = np.tile(w_row, (len(self.input_indices), 1))
        
        # Matrix multiplication: (k_h*k_w*in_ch, out_ch).T @ (k_h*k_w*in_ch, num_patches)
        # Result: (out_ch, num_patches)
        out = w_row.T @ cols
        
        # Reshape to output format
        out = out.T.reshape(out_h, out_w, self.output_channels)
        
        # Add bias
        out += self.bias
        
        logger.debug(f"out_shape={out.shape}")
        return out

    def _forward_inference(self, x, y=None):      
        x = self._do_padding(x)
        return self._compute_output(x)

    def _forward_train(self, x, y=None):
        self.x = self._do_padding(x)
        return self._compute_output(self.x)

    def _backward(self, gradient):
        """Compute gradients using optimized im2col approach."""
        out_h, out_w, _ = gradient.shape
        
        # Convert input to column matrix (reuse from forward pass)
        cols = self._im2col(self.x)  # Shape: (k_h * k_w * in_ch, num_patches)
        
        # Reshape gradient to column format
        grad_cols = gradient.reshape(-1, self.output_channels).T  # (out_ch, num_patches)
        
        # Compute weight gradient
        # grad_w = cols @ grad_cols.T
        # Shape: (k_h * k_w * in_ch, out_ch)
        grad_w = cols @ grad_cols.T
        
        # Reshape weight gradient back to original shape
        if len(self.input_indices) < self.x.shape[2]:
            # For sparse connectivity, sum over the tiled dimension
            grad_w_reshaped = grad_w.reshape(len(self.input_indices), self.kernel_height, self.kernel_width, self.output_channels)
            self.grad_weights = grad_w_reshaped.sum(axis=0)
        else:
            self.grad_weights = grad_w.reshape(self.kernel_height, self.kernel_width, self.output_channels)
        
        # Compute input gradient
        # grad_cols_in = w.T @ grad_cols
        w_row = self.weights.reshape(-1, self.output_channels)
        if len(self.input_indices) < self.x.shape[2]:
            w_row = np.tile(w_row, (len(self.input_indices), 1))
        
        grad_cols_in = w_row @ grad_cols  # (k_h * k_w * in_ch, num_patches)
        
        # Convert column gradient back to image format
        grad_in = self._col2im(grad_cols_in, self.x.shape)
        
        # Bias gradient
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
from loguru import logger
from .module import Module
import numpy as np
from vanillamnist import NetworkStateManager, State

class FC(Module):
    """Fully connected layer."""

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

    def __repr__(self):
        return f"FC(in_dim={self.input_dim}, out_dim={self.output_dim})"

    def _forward_count(self, x):
        out_shape = (self.output_dim, 1)
        num_params = self.input_dim * self.output_dim + self.output_dim
        return out_shape, num_params

    def _forward_init(self, x):
        pass
        # self.weights = np.zeros((output_dim, input_dim), dtype=np.float32)
        # self.bias = np.zeros((output_dim, 1), dtype=np.float32)

    def _forward_inference(self, x):
        return np.matmul(self.weights, x) + self.bias

    def _forward_train(self, x):
        pass

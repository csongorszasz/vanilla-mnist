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
        out_shape = self.output_shape_from_input(x)
        num_params = self.input_dim * self.output_dim + self.output_dim
        return out_shape, num_params

    def _forward_init(self, x):
        a = -2.4 / self.fan_in()
        b = 2.4 / self.fan_in()
        sample = np.random.random_sample((self.output_dim, self.input_dim))
        self.weights = a + sample * (b-a)
        self.bias = np.zeros((self.output_dim,))
        return self.output_shape_from_input(x)

    def _forward_inference(self, x):
        return np.matmul(self.weights, x) + self.bias.reshape(-1, 1)

    def _forward_train(self, x):
        pass

    def fan_in(self):
        return self.input_dim    

    def output_shape_from_input(self, x):
        return (self.output_dim, 1)
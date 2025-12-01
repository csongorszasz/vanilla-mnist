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

    def _forward_count(self, x, y=None):
        out_shape = self.output_shape_from_input(x)
        num_params = self.input_dim * self.output_dim + self.output_dim
        return out_shape, num_params

    def _forward_init(self, x, y=None):
        a = -2.4 / self.fan_in()
        b = 2.4 / self.fan_in()
        sample = np.random.random_sample((self.output_dim, self.input_dim))
        self.weights = a + sample * (b-a)
        self.bias = np.zeros((self.output_dim,))
        return self.output_shape_from_input(x)

    def _forward_inference(self, x, y=None):
        return np.matmul(self.weights, x) + self.bias.reshape(-1, 1)

    def _forward_train(self, x, y=None):
        self.x = x
        return np.matmul(self.weights, x) + self.bias.reshape(-1, 1)

    def backward(self, gradient):
        grad_in = gradient @ self.weights # gradient w.r.t. the input
        self.grad_weights = self.x @ gradient
        self.grad_bias = gradient
        return grad_in

    def update(self):
        raise NotImplementedError
    
    def fan_in(self):
        return self.input_dim    

    def output_shape_from_input(self, x):
        return (self.output_dim, 1)
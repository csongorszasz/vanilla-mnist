from loguru import logger
from .module import Module
import numpy as np

class FC(Module):
    """Fully connected layer."""

    def __init__(self, input_dim, output_dim):
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        self.weights = np.zeros((output_dim, input_dim), dtype=np.float32)
        self.bias = np.zeros((output_dim, 1), dtype=np.float32)

    def forward(self, x):
        super().forward(x)
        out = np.matmul(self.weights, x) + self.bias
        return out
        
    def backward(self, gradient):
        super().backward(gradient)
        pass

    
    
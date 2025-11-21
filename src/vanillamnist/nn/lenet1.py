import numpy as np
from .module.fc import FC
from .module.conv import Conv
from .activation import *
from PIL import Image
from .module.module import Module
from loguru import logger

class LeNet1(Module):
    """LeNet-1 convolutional neural network architecture.

    Input: 8-bit grayscale image.
    Output: value of the recognized digit in the image.

    Note:
        Activation functions have to be added in the forward step manually.
        This allows for greater flexibility when defining a model architecture.
    """

    def __init__(self):
        # network layers
        # [
        #     convolutional (12 feature maps of size 8x8)
        #     scaled hyperbolic tangent
        #     pooling/subsampling (12 feature maps of size 4x4, subsampling from 8/12 feature maps of previous layer)
        #     scaled hyperbolic tangent
        #     fully connected (30 units)
        #     scaled hyperbolic tangent
        #     output (10 units)
        # ]
        self.conv = Conv(5, 5, 1, 12, 0, 1)
        self.pool = ...
        self.fc1 = FC(768, 30)
        self.fc2 = FC(30, 10)
        
        # activation functions
        self.activation1 = TanH(A=..., S=...)
        self.activation2 = Sigmoid()

        # Computational graph adjacency lists. One for forward pass, and another with reversed edges for backward pass
        self.comp_graph_fwd = None
        self.comp_graph_bwd = None

    @staticmethod
    def preprocess(image):
        """Prepare raw image for being passed through this network.

        Convert to grayscale if needed, resize, standardize.

        Args:
            image (PIL.Image): Input image.

        Returns:
            np.ndarray: Preprocessed image.
        """
        logger.debug(f"raw image object: {image}")
        # enforce grayscale
        grayscale = image.convert('L')
        # resize to 16x16
        resized = grayscale.resize((16, 16), Image.Resampling.BILINEAR)
        logger.debug(f"grayscale, resized image object: {resized}")
        # standardize
        resized_np = np.array(resized)
        mean, std = resized_np.mean(), resized_np.std()
        logger.debug(f"original pixel value distribution: mean={mean}, std={std}")
        resized_np = (resized_np - mean) / std
        logger.debug(f"standardized pixel value distribution: mean={resized_np.mean()}, std={resized_np.std()}")
        return resized_np

    def forward(self, x):
        out = self.conv.forward(x)
        out = self.activation1.apply(x)
        out = self.pool.forward(out)
        out = self.activation1.apply(x)
        out = self.fc1.forward(out)
        out = self.activation1.apply(x)
        out = self.fc2.forward(out)
        # sigmoid ?

        return out
        
    def backward(self, gradient):
        super().backward(gradient)
        pass
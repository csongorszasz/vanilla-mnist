import numpy as np
from .module.fc import FC
from .module.conv import Conv
from .activation import *
from PIL import Image

class LeNet1:
    """LeNet-1 convolutional neural network architecture.

    Takes an input image and outputs the recognized digit on that image.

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

    def _preprocess(self, image):
        # - resize to 16x16
        image_pil = Image.fromarray(image)
        resized_pil = image_pil.resize((16, 16), Image.Resampling.BILINEAR)
        resized_np = np.array(resized_pil)
        # - if image with color, convert to grayscale
        ...
        # - standardize
        resized_np = (resized_np - resized_np.mean()) / resized_np.std()
        return resized_np

    def forward(self, x):
        raise NotImplementedError
        x_preprocessed = self._preprocess(x)
        out = self.conv.forward(x_preprocessed)
        out = self.activation1.apply(x)
        out = self.pool.forward(out)
        out = self.activation1.apply(x)
        out = self.fc1.forward(out)
        out = self.activation1.apply(x)
        out = self.fc2.forward(out)
        # sigmoid ?

        return out
        
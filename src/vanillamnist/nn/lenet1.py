import numpy as np
from .module.fc import FC
from .module.conv import Conv
from .activation import *
from PIL import Image
from .module.module import Module
from loguru import logger
from vanillamnist import NetworkStateManager, State

class LeNet1(Module):
    """LeNet-1 convolutional neural network architecture.

    Input: 16x16 8-bit grayscale image.
    Output: value of the recognized digit in the image.
    """

    INPUT_SHAPE = (16, 16, 1)

    def __init__(self, weights_path=None):
        super().__init__()

        self.weights_path = weights_path
        self.weights_initialized = False

        # layer 1
        self.conv1 = Conv(5, 5, 1, 12, 2, -1.0, 2) # feature maps of 8x8
    
        # layer2: overlapping block sparse structure
        self.conv2_1 = Conv(5, 5, 8, 4, 2, -1.0, 2, input_indices=[0,1,2,3,4,5,6,7]) # feature maps of 4x4
        self.conv2_2 = Conv(5, 5, 8, 4, 2, -1.0, 2, input_indices=[4,5,6,7,8,9,10,11]) # feature maps of 4x4
        self.conv2_3 = Conv(5, 5, 8, 4, 2, -1.0, 2, input_indices=[0,1,2,3,8,9,10,11]) # feature maps of 4x4

        # layer 3    
        self.fc1 = FC(192, 30)

        # output layer
        self.fc2 = FC(30, 10)
        
        # activation functions
        self.tanh = TanH(A=1.7159, S=2/3)
        self.sigmoid = Sigmoid()

        # Computational graph adjacency lists. One for forward pass, and another with reversed edges for backward pass
        self.comp_graph_fwd = None
        self.comp_graph_bwd = None

    def __repr__(self):
        return "LeNet1()"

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
        resized_np = resized_np.reshape(16, 16, 1)  # add channel dimension
        logger.debug(f"final preprocessed image shape: {resized_np.shape}")
        return resized_np

    def count_parameters(self):
        """
        Traverse the network by a forward pass, and create a report of the number of free parameters at each layer.
        
        Returns:
            dict: Mapping from layer names to number of parameters.
        """
        NetworkStateManager.set(State.COUNT)
        report = dict()
        total_params = 0
        prev_out_shape = LeNet1.INPUT_SHAPE
        for layer_idx, (out_shape, num_params) in enumerate(self.forward(self.INPUT_SHAPE)):
            report[f"Layer{layer_idx+1}"] = dict(input_shape=prev_out_shape, output_shape=out_shape, num_parameters=num_params)
            total_params += num_params
            prev_out_shape = out_shape
        report["TotalParameters"] = total_params
        return report

    def init_weights(self, path=None):
        """Creates the weight tensors. If path to an input file is given, loads weights from there. Else, initializes randomly."""
        NetworkStateManager.set(State.INIT)
        if path:
            logger.info(f"loading weights from: {path}")
            ...
        else:
            logger.info(f"initializing weights randomly")
            self.forward(self.INPUT_SHAPE)
        logger.info(f"weights initialized")
        self.weights_initialized = True

    def inference(self, x):
        if not self.weights_initialized:
            raise RuntimeError("weights not initialized; call init_weights() before inference")
        NetworkStateManager.set(State.INFERENCE)
        return self.forward(x)

    def _forward_count(self, x):
        # hidden layer number 1
        h1 = self.conv1.forward(x)

        # hidden layer number 2
        h2_1 = self.conv2_1.forward(h1[0])
        h2_2 = self.conv2_2.forward(h1[0])
        h2_3 = self.conv2_3.forward(h1[0])
        logger.debug(f"h2_1={h2_1}, h2_2={h2_2}, h2_3={h2_3}")
        h2 = (
            (h2_1[0][0], h2_1[0][1], h2_1[0][2] + h2_2[0][2] + h2_3[0][2]), 
            h2_1[1] + h2_2[1] + h2_3[1]
        )

        # hidden layer number 3
        h2_flat = (h2[0][0] * h2[0][1] * h2[0][2], 1) # flatten
        h3 = self.fc1.forward(h2_flat)

        # output layer
        out = self.fc2.forward(h3[0])

        return (h1, h2, h3, out)

    def _forward_init(self, x):
        # hidden layer number 1
        h1 = self.conv1.forward(x)

        # hidden layer number 2
        h2_1 = self.conv2_1.forward(h1)
        h2_2 = self.conv2_2.forward(h1)
        h2_3 = self.conv2_3.forward(h1)
        logger.debug(f"h2_1={h2_1}, h2_2={h2_2}, h2_3={h2_3}")
        h2 = (h2_1[0], h2_1[1], h2_1[2] + h2_2[2] + h2_3[2])

        # hidden layer number 3
        h2_flat = (h2[0] * h2[1] * h2[2], 1) # flatten
        h3 = self.fc1.forward(h2_flat)

        # output layer
        out = self.fc2.forward(h3)

    def _forward_inference(self, x):
        if x.shape != LeNet1.INPUT_SHAPE:
            raise ValueError(f"Invalid input shape: expected {LeNet1.INPUT_SHAPE}, got {x.shape}")

        # hidden layer number 1
        h1 = self.conv1.forward(x)
        h1 = self.tanh.apply(h1)

        # hidden layer number 2
        h2_1 = self.conv2_1.forward(h1) # 4x4x4
        h2_2 = self.conv2_2.forward(h1) # 4x4x4
        h2_3 = self.conv2_3.forward(h1) # 4x4x4
        h2 = np.concatenate((h2_1, h2_2, h2_3), axis=2)  # 4x4x12
        h2 = self.tanh.apply(h2)

        # hidden layer number 3
        h3 = self.fc1.forward(h2.reshape(-1, 1)) # flatten
        h3 = self.tanh.apply(h3)

        # output layer
        out = self.fc2.forward(h3)
        out = self.tanh.apply(out)

        # ? out = self.sigmoid.apply(out)

        return out

    def _forward_train(self, x):
        raise NotImplementedError

    def backward(self, gradient):
        pass

    def fan_in(self):
        raise NotImplementedError

    def output_shape_from_input(self, x):
        raise NotImplementedError
import pytest
import numpy as np
from PIL import Image
from vanillamnist.nn.lenet1 import LeNet1
from loguru import logger
import json
from vanillamnist.nn import loss
import pandas as pd
from vanillamnist.dataset import load_batch
from vanillamnist import NetworkStateManager, State

class TestLeNet1Preprocess:
    @pytest.fixture(autouse=True)
    def reset_random_seed(self):
        """Automatically reset random seed before each test."""
        np.random.seed(42)

    @pytest.fixture
    def grayscale_test_image_pil(self):
        """Create a simple 28x28 grayscale image with random pixels."""
        random_image_array = (np.random.rand(28, 29) * 255).astype(np.uint8)
        return Image.fromarray(random_image_array, mode='L')

    @pytest.fixture
    def color_test_image_pil(self):
        """Create a simple 28x28 RGB color image with random pixels."""
        random_image_array = (np.random.rand(28, 29, 3) * 255).astype(np.uint8)
        return Image.fromarray(random_image_array, mode='RGB')

    def test_resizes_to_16x16(self, grayscale_test_image_pil):
        result = LeNet1.preprocess(grayscale_test_image_pil)

        assert result.shape == (16, 16, 1)

    def test_converts_color_to_grayscale(self, color_test_image_pil):            
        result = LeNet1.preprocess(color_test_image_pil)
        
        assert len(result.shape) == 3
        assert result.shape[2] == 1
        
    def test_flatten_deflatten_unchanged(self, grayscale_test_image_pil):
        result = LeNet1.preprocess(grayscale_test_image_pil)

        flattened = result.flatten().reshape(16, 16, 1)
        
        assert np.array_equal(result, flattened)

class TestLeNet1Forward:
    @pytest.fixture(autouse=True)
    def reset_random_seed(self):
        """Automatically reset random seed before each test."""
        np.random.seed(42)

    @pytest.fixture
    def new_model(self):
        return LeNet1()

    def test_count_parameters_1(self, new_model):
        report = new_model.count_parameters()
        logger.debug(f"\n{json.dumps(report, indent=2)}")

        assert report["Layer1"]["num_parameters"] == 1068
        assert report["Layer2"]["num_parameters"] == 2592
        assert report["Layer3"]["num_parameters"] == 5790
        assert report["Layer4"]["num_parameters"] == 310
        assert report["TotalParameters"] == 9760

    def test_weight_init(self, new_model):
        new_model.init_weights()

        assert new_model.conv1.weights.shape == (5, 5, 12)
        assert new_model.conv1.bias.shape == (8, 8, 12)

        assert new_model.conv2_1.weights.shape == (5, 5, 4)
        assert new_model.conv2_1.bias.shape == (4, 4, 4)

        assert new_model.fc1.weights.shape == (30, 192)
        assert new_model.fc1.bias.shape == (30,)

        assert new_model.fc2.weights.shape == (10, 30)
        assert new_model.fc2.bias.shape == (10,)
    
    def test_count_parameters_2(self, new_model):
        new_model.init_weights()
        assert new_model.conv1.weights.flatten().shape[0] + new_model.conv1.bias.flatten().shape[0] == 1068
        layer2_weights = np.concatenate((new_model.conv2_1.weights, new_model.conv2_2.weights, new_model.conv2_3.weights), axis=2)
        layer2_bias = np.concatenate((new_model.conv2_1.bias, new_model.conv2_2.bias, new_model.conv2_3.bias), axis=2)
        assert new_model.conv2_1.input_channels * layer2_weights.flatten().shape[0] + layer2_bias.flatten().shape[0] == 2592
        assert new_model.fc1.weights.flatten().shape[0] + new_model.fc1.bias.shape[0] == 5790
        assert new_model.fc2.weights.flatten().shape[0] + new_model.fc2.bias.shape[0] == 310

    def test_inference(self, new_model):
        new_model.init_weights()
        dummy_input = np.random.rand(16, 16, 1)
        output = new_model.inference(dummy_input)

        assert output.shape == (10,)
        
class TestLenet1Backward:
    def test_loss_calculation(self):
        output_activations = np.array([9, 8, 7, 6, 5, 4, 3, 2, 1, 0])
        target = -np.ones((10))
        target[2] = 1.0  # suppose the correct class is '2'

        mse_loss = loss.MeanSquaredError()
        loss_value = mse_loss.eval(output_activations, target)
        loss_grad = mse_loss.grad(output_activations, target)

        logger.debug(f"MSEloss={loss_value}")
        logger.debug(f"MSEloss_grad={loss_grad}")
        
        """
        MSE = 1/10 * ( (9-(-1))^2 + (8-(-1))^2 + (7-1)^2 + (6-(-1))^2 + ... + (0-(-1))^2 )
            = 1/10 * ( 100 + 81 + 36 + 49 + 36 + 25 + 16 + 9 + 4 + 1 )
            = 1/10 * 357
            = 35.7
        d(MSE)/dx_0 = 2/10 * (9 - -1)
        d(MSE)/dx_1 = 2/10 * (8 - -1)
        d(MSE)/dx_2 = 2/10 * (7 - 1)
        d(MSE)/dx_3 = 2/10 * (6 - -1)
        d(MSE)/dx_4 = 2/10 * (5 - -1)
        d(MSE)/dx_5 = 2/10 * (4 - -1)
        d(MSE)/dx_6 = 2/10 * (3 - -1)
        d(MSE)/dx_7 = 2/10 * (2 - -1)
        d(MSE)/dx_8 = 2/10 * (1 - -1)
        d(MSE)/dx_9 = 2/10 * (0 - -1)
        """
        assert np.allclose([loss_value], [35.7])
        assert np.allclose(loss_grad, [2.0, 1.8, 1.2, 1.4, 1.2, 1.0, 0.8, 0.6, 0.4, 0.2])

class TestLenet1ForwardBackward:
    @pytest.fixture(autouse=True)
    def reset_random_seed(self):
        """Automatically reset random seed before each test."""
        np.random.seed(42)

    @pytest.fixture
    def new_model(self):
        return LeNet1()

    @pytest.fixture
    def random_train_data(self):
        images = []
        labels = []
        for _ in range(100):
            img = np.random.rand(16, 16, 1)
            label = np.random.randint(0, 10)
            images.append(img)
            labels.append(label)
        return (np.array(images), np.array(labels))

    @pytest.mark.parametrize("batch_size", [1, 5, 10])
    def test_process_train_batch(self, new_model, random_train_data, batch_size):
        new_model.init_weights()

        NetworkStateManager.set(State.TRAIN)
        batch = next(load_batch(random_train_data, batch_size))

        _, loss_ = new_model._process_train_batch(batch)

        logger.debug(f"Loss after processing batch: {loss_}")

        assert isinstance(loss_, float)
        assert loss_ >= 0.0

import pytest
import numpy as np
from PIL import Image
from vanillamnist.nn.lenet1 import LeNet1
from loguru import logger
import json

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

        assert result.shape == (16, 16)

    def test_converts_color_to_grayscale(self, color_test_image_pil):            
        result = LeNet1.preprocess(color_test_image_pil)
        
        assert len(result.shape) == 2
        assert result.shape == (16, 16)
    
    def test_pixel_values_standardized(self, grayscale_test_image_pil):        
        result = LeNet1.preprocess(grayscale_test_image_pil)

        assert np.isclose(np.mean(result), 0, atol=1e-1)
        assert np.isclose(np.std(result), 1, atol=1e-1)
        

class TestLeNet1Forward:
    @pytest.fixture
    def new_model(self):
        return LeNet1()

    def test_count_parameters(self, new_model):
        report = new_model.count_parameters()
        logger.debug(f"\n{json.dumps(report, indent=2)}")

        assert report["Layer1"]["num_parameters"] == 1068
        assert report["Layer2"]["num_parameters"] == 2592
        assert report["Layer3"]["num_parameters"] == 5790
        assert report["Layer4"]["num_parameters"] == 310
        assert report["TotalParameters"] == 9760

    def test_weight_init(self, new_model):
        new_model.init_weights()

        assert new_model.conv1.weights.shape == (5, 5, 1, 12)
        assert new_model.conv1.bias.shape == (12,)

        assert new_model.conv2_1.weights.shape == (5, 5, 8, 4)
        assert new_model.conv2_1.bias.shape == (4,)

        assert new_model.fc1.weights.shape == (30, 192)
        assert new_model.fc1.bias.shape == (30,)

        assert new_model.fc2.weights.shape == (10, 30)
        assert new_model.fc2.bias.shape == (10,)
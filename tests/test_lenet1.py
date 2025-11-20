import pytest
import numpy as np
from vanillamnist.nn.lenet1 import LeNet1

class TestLeNet1Preprocess:
    @pytest.fixture(autouse=True)
    def reset_random_seed(self):
        """Automatically reset random seed before each test."""
        np.random.seed(42)

    @pytest.fixture
    def model(self):
        return LeNet1()

    def test_resizes_to_16x16(self, model):
        # arrange
        test_image = np.random.rand(28, 28)
        
        # act
        result = model._preprocess(test_image)

        # assert
        assert result.shape == (16, 16)

    def test_converts_color_to_grayscale(self, model):
        # Create a color image (H, W, 3)
        color_image = np.random.rand(28, 28, 3)
        
        result = model._preprocess(color_image)
        
        assert len(result.shape) == 2
        assert result.shape == (16, 16)
    
    def test_handles_grayscale_input(self, model):
        grayscale_image = np.random.rand(28, 28)
        
        result = model._preprocess(grayscale_image)
        
        assert result.shape == (16, 16)
    
    def test_pixel_values_standardized(self, model):
        test_image = np.random.rand(28, 28) * 255  # simulate pixel values 0-255
        
        result = model._preprocess(test_image)

        assert np.isclose(np.mean(result), 0, atol=1e-1)
        assert np.isclose(np.std(result), 1, atol=1e-1)

    @pytest.mark.parametrize("input_size", [(20, 20), (32, 32), (14, 14)])
    def test_various_input_sizes(self, model, input_size):
        test_image = np.random.rand(*input_size)
        
        result = model._preprocess(test_image)
        
        assert result.shape == (16, 16), f"Input {input_size} should resize to 16x16"
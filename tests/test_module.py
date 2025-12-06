import pytest
import numpy as np
from vanillamnist.nn.module.fc import FC
from vanillamnist.nn.module.conv import Conv
from vanillamnist import NetworkStateManager, State

class TestFC:
    @pytest.fixture
    def input_3(self):
        return np.array([1.0, 2.0, 3.0])  # shape (3,)

    def test_count_parameters_single_layer(self):
        NetworkStateManager.set(State.COUNT)
        input_shape = (8, 1)
        fc = FC(8, 8)
        
        out_shape, num_params = fc.forward(input_shape)
        
        assert num_params == 72 # 8*8+8

    def test_count_parameters_two_layers(self):
        NetworkStateManager.set(State.COUNT)
        input_shape = (8, 1)
        fc1 = FC(8, 4)
        fc2 = FC(4, 4)

        out_shape1, num_params1 = fc1.forward(input_shape)
        out_shape2, num_params2 = fc2.forward(out_shape1)

        assert num_params1 + num_params2 == 56 # 8*4+4 + 4*4+4 = 56

    def test_forward(self, input_3):
        """
        W*X = [0.1*1.0+0.2*2.0+0.3*3.0, 0.4*1.0+0.5*2.0+0.6*3.0] = [0.1+0.4+0.9, 0.4+1+1.8] = [1.4, 3.2]
        W*X+b = [1.4, 3.2] + [0.1, 0.2] = [1.5, 3.4]
        """
        NetworkStateManager.set(State.TRAIN)
        fc = FC(3, 2)
        fc.weights = np.array([[0.1, 0.2, 0.3],
                               [0.4, 0.5, 0.6]])
        fc.bias = np.array([0.1, 0.2])

        out = fc.forward(input_3)

        assert np.allclose(out, np.array([1.5, 3.4]))

    def test_backward(self, input_3):
        NetworkStateManager.set(State.TRAIN)
        fc = FC(3, 2)
        fc.weights = np.array([[0.1, 0.2, 0.3],
                               [0.4, 0.5, 0.6]])
        fc.bias = np.array([0.1, 0.2])

        # Perform forward pass to store input
        fc.forward(input_3)

        gradient = np.array([0.1, 0.2])
        grad_in = fc.backward(gradient)

        expected_grad_in = np.array([0.09, 0.12, 0.15])
        expected_grad_weights = np.array([[0.1, 0.2],
                                          [0.2, 0.4],
                                          [0.3, 0.6]])
        expected_grad_bias = np.array([0.1, 0.2])
        assert np.allclose(grad_in, expected_grad_in)
        assert np.allclose(fc.grad_weights, expected_grad_weights)
        assert np.allclose(fc.grad_bias, expected_grad_bias)

class TestConv:
    def test_count_parameters_single_layer(self):
        NetworkStateManager.set(State.COUNT)
        input_shape = (8, 8, 1)
        conv = Conv(kernel_width=3, kernel_height=3, input_channels=1, output_channels=3)

        out_shape, num_params = conv.forward(input_shape)

        assert num_params == 135 # 3*3*1*3 + 3*6*6

    def test_count_parameters_two_layers(self):
        NetworkStateManager.set(State.COUNT)
        input_shape = (16, 16, 1)
        conv1 = Conv(kernel_width=5, kernel_height=5, input_channels=1, output_channels=4)
        conv2 = Conv(kernel_width=3, kernel_height=3, input_channels=4, output_channels=2)

        out_shape1, num_params1 = conv1.forward(input_shape)
        out_shape2, num_params2 = conv2.forward(out_shape1)

        assert num_params1 + num_params2 == 948 # 5*5*1*4+4*12*12 + 3*3*4*2+2*10*10 = 676 + 272 = 948

    def test_correct_shape_with_stride(self):
        NetworkStateManager.set(State.COUNT)
        input_shape = (8, 8, 1)
        conv = Conv(kernel_width=3, kernel_height=3, input_channels=1, output_channels=1, stride=2)

        out_shape, num_params = conv.forward(input_shape)

        assert out_shape == (3, 3, 1) # (8-3+1) / 2 = 3

    def test_correct_shape_with_padding(self):
        NetworkStateManager.set(State.COUNT)
        input_shape = (8, 8, 1)
        conv = Conv(kernel_width=5, kernel_height=5, input_channels=1, output_channels=1, padding=2)

        out_shape, num_params = conv.forward(input_shape)

        assert out_shape == (8, 8, 1) # 8-5+1 + 2*2 = 8

    def test_correct_shape_with_padding_and_stride(self):
        NetworkStateManager.set(State.COUNT)
        input_shape = (8, 8, 1)
        conv = Conv(kernel_width=3, kernel_height=3, input_channels=1, output_channels=1, padding=4, stride=2)

        out_shape, num_params = conv.forward(input_shape)

        assert out_shape == (7, 7, 1) # (8-3+1 + 2*4) / 2 = 14 / 2 = 7

    @pytest.fixture
    def tensor_2x2_frame_1_channel(self):
        channel_in = np.array([[0.0, 1.0],
                               [2.0, 3.0]]) # 2x2
        return channel_in[:, :, np.newaxis]  # 2x2x1

    @pytest.fixture
    def tensor_2x2_frame_2_channel(self):
        channel_in_1 = np.array([[0.0, 1.0],
                                 [2.0, 3.0]]) # 2x2
        channel_in_2 = np.array([[1.0, 2.0],
                                 [3.0, 4.0]]) # 2x2
        return np.stack([channel_in_1, channel_in_2], axis=-1) # 2x2x2

    @pytest.fixture
    def tensor_3x3_frame_1_channel(self):
        channel_in = np.array([[0.0, 1.0, 2.0],
                               [3.0, 4.0, 5.0],
                               [6.0, 7.0, 8.0]]) # 3x3
        return channel_in[:, :, np.newaxis]  # 3x3x1
    
    @pytest.fixture
    def tensor_3x3_frame_2_channel(self):
        channel_in_1 = np.array([[0.0, 1.0, 2.0], 
                                 [3.0, 4.0, 5.0],
                                 [6.0, 7.0, 8.0]]) # 3x3
        channel_in_2 = np.array([[1.0, 2.0, 3.0],
                                 [4.0, 5.0, 6.0],
                                 [7.0, 8.0, 9.0]]) # 3x3
        return np.stack([channel_in_1, channel_in_2], axis=-1) # 3x3x2

    def test_compute_output_single_input_single_output_channel(self, tensor_3x3_frame_1_channel, tensor_2x2_frame_1_channel):
        input_data = tensor_3x3_frame_1_channel
        
        conv = Conv(kernel_width=2, kernel_height=2, input_channels=1, output_channels=1, padding=0, stride=1)
        conv.weights = tensor_2x2_frame_1_channel
        conv.weights = conv.weights[:, :, :, np.newaxis] # 2x2x2x1 (1 output channel)
        conv.bias = np.array([0])

        output = conv._compute_output(input_data)

        expected_output = np.array([[ 19.,  25.],
                                    [ 37.,  43.]])
        expected_output = expected_output[:, :, np.newaxis]  # 2x2x1
        
        assert output.shape == expected_output.shape
        assert np.allclose(output, expected_output)
        
    def test_compute_output_multi_input_single_output_channel(self, tensor_3x3_frame_2_channel, tensor_2x2_frame_2_channel):
        input_data = tensor_3x3_frame_2_channel
        
        conv = Conv(kernel_width=2, kernel_height=2, input_channels=2, output_channels=1, padding=0, stride=1)
        conv.weights = tensor_2x2_frame_2_channel
        conv.weights = conv.weights[:, :, :, np.newaxis] # 2x2x2x1 (1 output channel)
        conv.bias = np.array([0])

        output = conv._compute_output(input_data)

        expected_output = np.array([[ 56.,  72.],
                                    [104., 120.]])
        expected_output = expected_output[:, :, np.newaxis]  # 2x2x1
        
        assert output.shape == expected_output.shape
        assert np.allclose(output, expected_output)

    def test_compute_output_single_input_multi_output_channel(self, tensor_3x3_frame_2_channel, tensor_2x2_frame_2_channel):
        input_data = tensor_3x3_frame_2_channel
        
        conv = Conv(kernel_width=2, kernel_height=2, input_channels=2, output_channels=2, padding=0, stride=1)
        conv.weights = np.stack([tensor_2x2_frame_2_channel, tensor_2x2_frame_2_channel], axis=-1) # 2x2x2x2 (2 output channels)
        conv.bias = np.array([0, 0])

        output = conv._compute_output(input_data)

        expected_output = np.array([[ 56.,  72.],
                                    [104., 120.]])
        expected_output = np.stack([expected_output, expected_output], axis=-1)  # 2x2x2
        
        assert output.shape == expected_output.shape
        assert np.allclose(output, expected_output)

    def test_backward_shapes(self, tensor_3x3_frame_2_channel, tensor_2x2_frame_2_channel):
        NetworkStateManager.set(State.TRAIN)
        input_data = tensor_3x3_frame_2_channel
        
        conv = Conv(kernel_width=2, kernel_height=2, input_channels=2, output_channels=2, padding=0, stride=1)
        conv.weights = np.stack([tensor_2x2_frame_2_channel, tensor_2x2_frame_2_channel], axis=-1) # 2x2x2x2 (2 output channels)
        conv.bias = np.array([0, 0])

        # Perform forward pass to store input
        conv.forward(input_data)

        gradient = np.random.rand(2, 2, 2)  # shape should match output shape
        grad_in = conv.backward(gradient)

        assert grad_in.shape == input_data.shape
        assert conv.grad_weights.shape == conv.weights.shape
        assert conv.grad_bias.shape == conv.bias.shape

    def test_backward_values(self, tensor_3x3_frame_1_channel, tensor_2x2_frame_1_channel):
        NetworkStateManager.set(State.TRAIN)
        input_data = tensor_3x3_frame_1_channel
        
        conv = Conv(kernel_width=2, kernel_height=2, input_channels=1, output_channels=1, padding=0, stride=1)
        conv.weights = tensor_2x2_frame_1_channel
        conv.weights = conv.weights[:, :, :, np.newaxis] # 2x2x1x1 (1 output channel)
        conv.bias = np.array([0])

        # Perform forward pass to store input
        conv.forward(input_data)

        gradient = np.array([[[1.0, 2.0],
                              [3.0, 4.0]]])  # shape should match output shape
        gradient = gradient[:, :, :, np.newaxis]  # 2x2x1

        grad_in = conv.backward(gradient)

        expected_grad_in = np.array([[1.0, 2.4, 1.8],
                                     [4.2, 8.0, 5.4],
                                     [3.0, 5.6, 3.6]])
        expected_grad_in = expected_grad_in[:, :, np.newaxis]  # 3x3x1

        expected_grad_weights = np.array([[[10.0]], 
                                          [[22.0]]])
        expected_grad_weights = expected_grad_weights[:, :, :, np.newaxis]  # 2x2x1x1

        expected_grad_bias = np.array([10.0])

        assert np.allclose(grad_in, expected_grad_in)
        assert np.allclose(conv.grad_weights, expected_grad_weights)
        assert np.allclose(conv.grad_bias, expected_grad_bias)
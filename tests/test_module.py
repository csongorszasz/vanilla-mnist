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
        channel_in_2 = channel_in_1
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
        conv.bias = np.array([0])

        output = conv._compute_output(input_data)

        expected_output = np.array([[ 19.,  25.],
                                    [ 37.,  43.]])
        expected_output = expected_output[:, :, np.newaxis]  # 2x2x1
        
        assert output.shape == expected_output.shape
        assert np.allclose(output, expected_output)
        
    def test_compute_output_multi_input_single_output_channel(self, tensor_3x3_frame_2_channel, tensor_2x2_frame_1_channel):
        input_data = tensor_3x3_frame_2_channel
        
        conv = Conv(kernel_width=2, kernel_height=2, input_channels=2, output_channels=1, padding=0, stride=1)
        conv.weights = np.stack([tensor_2x2_frame_1_channel] * 2, axis=-1).reshape(2,2,2,1)
        conv.bias = np.array([0])

        output = conv._compute_output(input_data)

        expected_output = np.array([[ 44.,  56.],
                                    [80., 92.]])
        expected_output = expected_output[:, :, np.newaxis]  # 2x2x1
        
        assert output.shape == expected_output.shape
        assert np.allclose(output, expected_output)

    def test_compute_output_multi_input_multi_output_channel(self, tensor_3x3_frame_2_channel, tensor_2x2_frame_1_channel):
        input_data = tensor_3x3_frame_2_channel
        
        conv = Conv(kernel_width=2, kernel_height=2, input_channels=2, output_channels=2, padding=0, stride=1)
        conv.weights = np.stack([tensor_2x2_frame_1_channel] * 4, axis=-1).reshape(2,2,2,2)
        conv.bias = np.array([0, 0])

        output = conv._compute_output(input_data)

        expected_output = np.array([[ 44.,  56.],
                                    [80., 92.]])
        expected_output = np.dstack((expected_output, expected_output))  # 2x2x2
        
        assert output.shape == expected_output.shape
        assert np.allclose(output, expected_output)

    def test_backward_shapes(self, tensor_3x3_frame_2_channel, tensor_2x2_frame_2_channel):
        NetworkStateManager.set(State.TRAIN)
        input_data = tensor_3x3_frame_2_channel
        
        conv = Conv(kernel_width=2, kernel_height=2, input_channels=2, output_channels=2, padding=0, stride=1)
        # Weights should be shape (2*2*2, 2) = (8, 2)
        conv.weights = np.random.rand(8, 2)
        conv.bias = np.zeros((2,2,2))

        conv.forward(input_data) # perform forward pass to store input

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
        conv.bias = np.zeros((2,2,1))

        # Perform forward pass to store input
        conv.forward(input_data)

        gradient = np.array([[1.0, 2.0],
                             [3.0, 4.0]])
        gradient = gradient[:, :, np.newaxis]  # 2x2x1

        grad_in = conv.backward(gradient)

        expected_grad_in = np.array([[0.0, 1.0, 2.0],
                                     [2.0, 10.0, 10.0],
                                     [6.0, 17.0, 12.0]])
        expected_grad_in = expected_grad_in[:, :, np.newaxis]  # 3x3x1
        expected_grad_weights = np.array([[27.0, 37.0],
                                          [57.0, 67.0]])
        expected_grad_weights = expected_grad_weights[:, :, np.newaxis]
        expected_grad_bias = gradient

        assert np.allclose(grad_in, expected_grad_in)
        assert np.allclose(conv.grad_weights, expected_grad_weights)
        assert np.allclose(conv.grad_bias, expected_grad_bias)

    @pytest.mark.parametrize("padding,stride,kernel_width,kernel_height,input_channels,output_channels", [
        (0,1,2,2,1,1), (0,2,2,2,1,1), (1,1,2,2,1,1), (1,2,2,2,1,1),
        (0,1,3,3,1,1), (0,2,3,3,1,1), (1,1,3,3,1,1), (1,2,3,3,1,1), 
        (0,1,2,2,2,1), (1,1,3,3,2,2), (1,1,3,3,42,1024)
    ])
    def test_im2col_col2im_equal(self, padding, stride, kernel_width, kernel_height, input_channels, output_channels):
        input_data = np.array([[0.0, 1.0, 2.0, 3.0],
                               [4.0, 5.0, 6.0, 7.0],
                               [8.0, 9.0, 10.0,11.0],
                               [12.0,13.0,14.0,15.0]])
        input_data = input_data[:, :, np.newaxis]  # 4x4x1
        input_data = np.concatenate([input_data] * input_channels, axis=2)

        conv = Conv(kernel_width=kernel_width, kernel_height=kernel_height, input_channels=input_channels, output_channels=output_channels,padding=padding, stride=stride)

        input_data = conv._do_padding(input_data)
        cols = conv._im2col(input_data)
        reconstructed_img = conv._col2im(cols, input_data.shape[0], input_data.shape[1])

        assert reconstructed_img.shape == input_data.shape
        # if some cells are not matched by any patches, then the reconstructed image will have the default background value (inf) at those places
        # create a mask over valid cells for comparison
        mask = ~np.isinf(reconstructed_img)
        assert np.allclose(reconstructed_img[mask], input_data[mask])

class TestConvOverlappingBlockSparse:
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

    def test_forward_inference_single_output_channels(self):
        NetworkStateManager.set(State.INFERENCE)

        # 4-channel output from a Conv layer (only values of "1")
        input_tensor = np.ones((3,3,4))

        # layers and parameters
        conv1 = Conv(3, 3, 2, 1, 0, -1.0, 1, input_indices=[0,1]) # output feature map of 1x1
        conv1.weights = np.ones((3*3*2, 1))  # Shape (18, 1) for 3x3 kernel with 2 input channels
        conv1.bias = np.array([0.0])
        conv2 = Conv(3, 3, 2, 1, 0, -1.0, 1, input_indices=[2,3]) # output feature map of 1x1
        conv2.weights = np.ones((3*3*2, 1))  # Shape (18, 1)
        conv2.bias = np.array([0.0])
        conv3 = Conv(3, 3, 2, 1, 0, -1.0, 1, input_indices=[0,3]) # output feature map of 1x1
        conv3.weights = np.ones((3*3*2, 1))  # Shape (18, 1)
        conv3.bias = np.array([0.0])

        # forward pass
        out1 = conv1.forward(input_tensor)
        out2 = conv2.forward(input_tensor)
        out3 = conv3.forward(input_tensor)
        out_all = np.concatenate([out1, out2, out3], axis=2)

        expected_out = np.array([[[18.0, 18.0, 18.0]]])
        assert out_all.shape == (1, 1, 3)
        assert np.allclose(out_all, expected_out)

    def test_backward_single_output_channels(self):
        NetworkStateManager.set(State.TRAIN)

        # 4-channel output from a Conv layer (only values of "1")
        input_tensor = np.ones((3,3,4))
        # layers and parameters
        conv1 = Conv(3, 3, 2, 1, 0, -1.0, 1, input_indices=[0,1]) # output feature map of 1x1
        conv1.weights = np.ones((3*3*2, 1))  # Shape (18, 1)
        conv1.bias = np.array([0.0])
        conv2 = Conv(3, 3, 2, 1, 0, -1.0, 1, input_indices=[2,3]) # output feature map of 1x1
        conv2.weights = np.ones((3*3*2, 1))  # Shape (18, 1)
        conv2.bias = np.array([0.0])
        conv3 = Conv(3, 3, 2, 1, 0, -1.0, 1, input_indices=[0,3]) # output feature map of 1x1
        conv3.weights = np.ones((3*3*2, 1))  # Shape (18, 1)
        conv3.bias = np.array([0.0])
        # forward pass
        out1 = conv1.forward(input_tensor)
        out2 = conv2.forward(input_tensor)
        out3 = conv3.forward(input_tensor)
        out_all = np.concatenate([out1, out2, out3], axis=2)
        # backward pass
        gradient = np.ones_like(out_all) # assume the gradient of the loss function w.r.t. outputs is all ones
        grad_in = np.zeros_like(input_tensor)
        grad_in += conv1.backward(gradient[:, :, 0:1])
        grad_in += conv2.backward(gradient[:, :, 1:2])
        grad_in += conv3.backward(gradient[:, :, 2:3])
        expected_grad_in = np.dstack((
            np.full((3,3), 2.0),
            np.full((3,3), 1.0),
            np.full((3,3), 1.0),
            np.full((3,3), 2.0)
        ))
        assert np.allclose(grad_in, expected_grad_in)

    def test_forward_inference_multi_output_channels(self):
        NetworkStateManager.set(State.INFERENCE)

        # 4-channel output from a Conv layer (only values of "1")
        input_tensor = np.ones((3,3,4))

        # layers and parameters
        conv1 = Conv(3, 3, 2, 1, 1, -1.0, 1, input_indices=[0,1]) # output feature map of 3x3
        conv1.weights = np.ones((3*3*2, 1))  # Shape (18, 1)
        conv1.bias = np.array([0.0])
        conv2 = Conv(3, 3, 2, 1, 1, -1.0, 1, input_indices=[2,3]) # output feature map of 3x3
        conv2.weights = np.ones((3*3*2, 1))  # Shape (18, 1)
        conv2.bias = np.array([0.0])
        conv3 = Conv(3, 3, 2, 1, 1, -1.0, 1, input_indices=[0,3]) # output feature map of 3x3
        conv3.weights = np.ones((3*3*2, 1))  # Shape (18, 1)
        conv3.bias = np.array([0.0])

        # forward pass
        out1 = conv1._forward_inference(input_tensor)
        out2 = conv2._forward_inference(input_tensor)
        out3 = conv3._forward_inference(input_tensor)
        out_all = np.concatenate([out1, out2, out3], axis=2)

        expected_out_per_module = np.array([[-1, 3, -1],
                                            [3, 9, 3],
                                            [-1, 3, -1]]) * 2
        expected_out_per_module = expected_out_per_module[:, :, np.newaxis]
        expected_out_all = np.concatenate([expected_out_per_module] * 3, axis=2)
        assert np.allclose(out1, expected_out_per_module)
        assert np.allclose(out2, expected_out_per_module)
        assert np.allclose(out3, expected_out_per_module)
        assert np.allclose(out_all, expected_out_all)

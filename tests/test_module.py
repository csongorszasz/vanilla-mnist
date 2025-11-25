import pytest
import numpy as np
from vanillamnist.nn.module.fc import FC
from vanillamnist.nn.module.conv import Conv
from vanillamnist import NetworkStateManager, State

class TestFC:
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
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

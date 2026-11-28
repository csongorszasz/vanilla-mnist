"""Forward and backward passes of LeNet-1 that keep every intermediate tensor.

Mirrors LeNet1._forward_inference and LeNet1._backward (src/vanillamnist/nn/lenet1.py),
using the network's own layers. Nothing is updated.
"""
import sys
import numpy as np
from loguru import logger

logger.remove()
logger.add(sys.stderr, level="WARNING")

from vanillamnist import BEST_MODEL_PATH, NetworkStateManager, State  # noqa: E402
from vanillamnist.nn.lenet1 import LeNet1  # noqa: E402


def load_best():
    return LeNet1.from_pickle(BEST_MODEL_PATH)


def forward_internals(net, x):
    NetworkStateManager.set(State.INFERENCE)
    t = net.tanh.apply
    h1 = t(net.conv1.forward(x))
    h2 = t(np.concatenate([c.forward(h1) for c in (net.conv2_1, net.conv2_2, net.conv2_3)], axis=2))
    h3 = t(net.fc1.forward(h2.reshape(-1)))
    out = t(net.fc2.forward(h3))
    return dict(input=x, h1=h1, h2=h2, h3=h3, out=out)


def backward_internals(net, x, label):
    NetworkStateManager.set(State.TRAIN)
    out, loss, g = net.forward(x, label)
    g_out = g * net.tanh.grad(net.out)
    g_h3 = net.fc2.backward(g_out) * net.tanh.grad(net.h3)
    g_h2 = net.fc1.backward(g_h3).reshape(net.h2.shape) * net.tanh.grad(net.h2)
    g_h1 = (
        net.conv2_1.backward(g_h2[:, :, 0:4])
        + net.conv2_2.backward(g_h2[:, :, 4:8])
        + net.conv2_3.backward(g_h2[:, :, 8:12])
    ) * net.tanh.grad(net.h1)
    g_in = net.conv1.backward(g_h1)
    return dict(
        out=out, loss=loss,
        acts=dict(input=x, h1=net.h1_act, h2=net.h2_act, h3=net.h3_act, out=net.out_act),
        grads=dict(out=g_out, h3=g_h3, h2=g_h2, h1=g_h1, input=g_in),
        grad_w_conv1=net.conv1.grad_weights,
    )

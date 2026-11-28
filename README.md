<div align="center">

# vanilla-mnist

LeNet-1 (LeCun et al., 1989) [1] convolutional neural network in NumPy. Forward pass, backward pass, loss and optimiser written by hand. No ML frameworks.

</div>

<div align="center">

<img src="docs/img/demo-digits.gif" width="735" alt="drawing app with layer activations">

<sub>**Figure 1.** Drawing app and network activations.<br>**Left:** drawing app.<br>**Right:** the drawing replayed through the network. The 16×16 input feeds into hidden layer H1 (12 feature maps, 8×8), then H2 (12 maps, 4×4), then H3 (30 units), then 10 output units.<br>Grey levels show hyperbolic tangent (tanh) values from −1 (black) to +1 (white). The prediction is the largest output (orange).</sub>

</div>

## Gradient flow

<div align="center">

<img src="docs/img/gradient-flow.png" width="800" alt="forward activations and backward gradients for one test image">

<sub>**Figure 2.** Test image #33, a 4 that the model reads as 0.<br>**Top row:** activations in the forward pass.<br>**Bottom row:** gradients of the loss L in the backward pass, from the outputs back to the input. For H1, H2, H3 and out, the gradient is taken with respect to the values before tanh activation.<br>**Bottom panel:** $∂L/∂W$ for the 12 first-layer kernels. Stochastic gradient descent (SGD) would change them by $−0.003 × ∂L/∂W_{conv1}$.</sub>

</div>

## Convolution: nested loops (naive) vs vectorised (im2col)

<div align="center">

<img src="docs/img/conv-compare.png" width="800" alt="im2col matrices and timing bars">

<sub>**Figure 3.** Nested loops vs im2col.<br>**Top:** im2col on the same image for the first layer. Every 5×5 patch becomes one column, so the convolution is a single matrix product.<br>**Bottom:** time per training sample for the original nested-loop layer (`git show e1048c2:src/vanillamnist/nn/module/conv.py`) and the current one.<br>Both produce the same outputs and gradients. Mean over 500 test images, one at a time, with no weight update.</sub>

</div>

<div align="center">

<sub>**Table 1.** Time per sample and total training time.</sub>

| conv layer   | forward + backward (figure) | training step, incl. update | over 54 epochs |
| ------------ | --------------------------- | --------------------------- | --------- |
| nested loops | 11.3 ms / sample            | 18.2 ms / sample            | 16.34 h   |
| im2col       | 0.82 ms / sample            | 1.23 ms / sample            | 1.10 h    |

</div>

## Learning curves

<div align="center">

<img src="docs/img/learning-curves.png" width="700" alt="train and test error over 100 epochs">

<sub>**Figure 4.** Train and test error (top) and loss (bottom) over 100 epochs.<br>Stochastic gradient descent (SGD), learning rate 0.003, batch size 1, training set shuffled every epoch, mean squared error (MSE) on tanh outputs with ±1 targets. The model used by the app is the epoch-54 checkpoint: 1.95 % test error. The lowest test error in the log is 1.88 %, at epoch 78. LeCun et al. (1998) [2] report 1.7 %.</sub>

</div>

The architecture and training method come from LeCun et al. (1989) [1], which used US Postal Service digits (7,291 training images, 16×16), not MNIST. The 1.7 % is from the 1998 paper [2], which gives few training details. Possible causes of the 0.17 % test error gap: H2 connectivity and learning rates (not specified; I used Karpathy's choices [3]), the optimiser (1989 gives each weight its own step size from a diagonal Hessian estimate; I use plain SGD with one learning rate), and preprocessing (I downscale MNIST from 28×28 to 16×16).

```
models/20251222_190250/lenet1_20251222_190250_epochs54_trainAccuracy0.991917_trainAvgLoss0.006622_testAccuracy0.980500_testAvgLoss0.014035.pkl
```

## Run it

Python 3.14.

```
python -m venv .venv
source .venv/bin/activate
pip install -e .
main draw        # drawing app
main --help      # train, rand, ...
```

Regenerate the figures (from the repo root):

```
python scripts/readme/make_demo.py
python scripts/readme/make_gradient_flow.py
python scripts/readme/make_conv_compare.py
python scripts/readme/make_learning_curves.py
```

## AI disclosure

AI was used only for visualisation: the real-time training-monitoring plots, the drawing app's interface, and the README figures (`scripts/readme/`).
The LeNet-1 implementation itself (layers, forward and backward passes, loss, optimiser, training loop and preprocessing) was written by hand, and without ML frameworks.

## References

1. Y. LeCun, B. Boser, J. S. Denker, D. Henderson, R. E. Howard, W. Hubbard, and L. D. Jackel. 1989. Backpropagation applied to handwritten zip code recognition. Neural Comput. 1, 4 (Winter 1989), 541–551. [doi.org/10.1162/neco.1989.1.4.541](https://dl.acm.org/doi/10.1162/neco.1989.1.4.541)
2. Y. Lecun, L. Bottou, Y. Bengio and P. Haffner, "Gradient-based learning applied to document recognition," in Proceedings of the IEEE, vol. 86, no. 11, pp. 2278-2324, Nov. 1998, [doi: 10.1109/5.726791](https://ieeexplore.ieee.org/document/726791).
3. A. Karpathy, "Deep Neural Nets: 33 years ago and 33 years from now," 2022. https://karpathy.github.io/2022/03/14/lecun1989/

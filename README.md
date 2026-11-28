# vanilla-mnist

## About

Digit recognition from scratch. Pure implementation of the historical LeNet-1. No machine learning frameworks used.

## Demo

_The top bar displays a mapping of the model's output prediction values to a grayscale tone, ranging from black to white._

> Enumeration of digits 0 to 9

![digits0to9](demo/1-digits0to9.gif)

> Dotted patterns

![dotted](demo/2-dotted.gif)

> Transitioning between digits

![transitions](demo/3-transitions.gif)

## Training graph

![training-monitoring](models/20251222_190250/training_monitoring_metrics.png)

_Path to training logs:_

```
models/20251222_190250
```

_Path to best model:_

```
models/20251222_190250/lenet1_20251222_190250_epochs54_trainAccuracy0.991917_trainAvgLoss0.006622_testAccuracy0.980500_testAvgLoss0.014035.pkl
```

The best model obtained was trained for 54 epochs with an SGD optimizer, learning rate of 0.003, and batch size of 1, with shuffling of the training set in each epoch.

## Error rates

According to LeCun et al. (1998), they achieved 1.7% test error with the LeNet-1 trained on MNIST.

Despite my attempts, I only managed to reach 2.0% test error, which is just 0.3% shy of the target. Since some concrete implementation details are missing from the literature (H2 hidden layer connectivity, learning rates), it is difficult to get an exact match in scores.

To fill the gaps in the original paper's specification, I followed suggestions from Andrej Karpathy's blog post on reproducing LeNet-1: https://karpathy.github.io/2022/03/14/lecun1989/.

## Training times

_Hardware: Intel(R) Core(TM) i5-12450H CPU_

| Conv layer implementation | Time (per 1000 samples) | Total time (54 epochs) |
| ------------------------- | ----------------------- | ---------------------- |
| Nested for loops (naive)  | ~18.16 seconds          | ~16.34 hours           |
| Vectorized (optimal)      | ~1.23 seconds           | ~1.10 hours            |

> Speedup: **x14.76**

## Try it yourself

> Python version used: `3.14.0`

Setup virtual environment:

```
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Launch drawing app:

```
main draw
```

Explore other options:

```
main --help
```

## AI disclosure

AI was used only for visualisation: the real-time training-monitoring plots and the drawing app's interface.
The LeNet-1 implementation itself (layers, forward and backward passes, loss, optimiser, training loop and preprocessing) was written by hand, without ML frameworks.

## Bibliography

1. Y. LeCun et al., "Backpropagation Applied to Handwritten Zip Code Recognition," in Neural Computation, vol. 1, no. 4, pp. 541-551, Dec. 1989, doi: 10.1162/neco.1989.1.4.541. [http://yann.lecun.com/exdb/publis/pdf/lecun-89e.pdf]

   - LeNet-1 architectural and training details

2. Y. LeCun, L. Bottou, Y. Bengio and P. Haffner, "Gradient-based learning applied to document recognition," in Proceedings of the IEEE, vol. 86, no. 11, pp. 2278-2324, Nov. 1998, doi: 10.1109/5.726791. [http://yann.lecun.com/exdb/publis/pdf/lecun-01a.pdf]
   - test error scores from training LeNet-1 on MNIST

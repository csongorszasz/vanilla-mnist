# vanilla-mnist

### About

Pure Python implementation of LeNet-1 (the first end-to-end convolutional neural network), built from scratch without ML frameworks, for digit recognition.

### Demo

!

### Training monitoring history for the best model

_Training the best model was done through multiple sessions, and unfortunately I do not have a single continuous training graph._

Training session [1]
![training-session-](models/20251216_103054/training_monitoring_metrics.png)

Training session [2]
![training-session-](models/20251216_222012/training_monitoring_metrics.png)

Training session [3] _(after epoch **13** it seems to just overfit)_
![training-session-](models/20251216_232200/training_monitoring_metrics.png)

Training session [4] _(overfitting)_
![training-session-](models/20251217_141253/training_monitoring_metrics.png)

Training session [5] _(overfitting)_
![training-session-](models/20251217_170057/training_monitoring_metrics.png)

As shown in the training graphs, the model has stopped improving after _Training session 3 - epoch 13_, therefore we regard that version of the model as the optimum.

It is located at: `models/20251216_232200/lenet1_20251216_232200_epochs13_trainAccuracy0.981000_trainAvgLoss0.013827_testAccuracy0.971000_testAvgLoss0.019926.pkl`

In total, the best obtained model was trained for 46(30+3+13) epochs with an SGD optimizer and learning rate of 0.003, batch size of 1, and without shuffling the training set in each epoch. This equates to ~14 hours of running time on an Intel(R) Core(TM) i5-12450H CPU. On average, ~50-55 samples went through the forward and backward pass per second. Additional slowing factors include training monitoring, and model evaluation on the entire test set in each epoch.

It would be interesting to see the running time for training the same model on the same hardware, but implemented with a popular ML framework (e.g. PyTorch).

### Error rates

According to LeCun et al. (1998), they achieved 1.7% test error with the LeNet-1 trained on MNIST.

Despite my attempts, I only managed to reach 2.9% test error (97.1% accuracy). Since some concrete implementation details are missing from the literature (H2 hidden layer connectivity, learning rates), it is difficult to get an exact match in scores. However, this score is atleast better than the 5.0% test error presented in LeCun et al. (1989).

### Bibliography

1. Y. LeCun et al., "Backpropagation Applied to Handwritten Zip Code Recognition," in Neural Computation, vol. 1, no. 4, pp. 541-551, Dec. 1989, doi: 10.1162/neco.1989.1.4.541. [http://yann.lecun.com/exdb/publis/pdf/lecun-89e.pdf]

   - introduces the first end-to-end convolutional neural network (later named LeNet-1)

2. Y. LeCun, L. Bottou, Y. Bengio and P. Haffner, "Gradient-based learning applied to document recognition," in Proceedings of the IEEE, vol. 86, no. 11, pp. 2278-2324, Nov. 1998, doi: 10.1109/5.726791. [http://yann.lecun.com/exdb/publis/pdf/lecun-01a.pdf]
   - presents test error scores from training LeNet-1 on MNIST

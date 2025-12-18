import numpy as np
from .module.fc import FC
from .module.conv import Conv
from .activation import *
from PIL import Image
from .module.module import Module
from loguru import logger
from vanillamnist import NetworkStateManager, State, MODELS_DIR, TrainingParameters, TrainingMonitoring
import pandas as pd
from tqdm import tqdm
from ..dataset import load_batch
from . import loss, optimizer
import pickle
from datetime import datetime
from pathlib import Path

class LeNet1(Module):
    """LeNet-1 convolutional neural network architecture.

    Input: 16x16 8-bit grayscale image.
    Output: value of the recognized digit in the image.

    Note:
        Default loss function: :class:`<vanillamnist.nn.loss.MeanSquaredError>`
        Default optimizer: :class:`<vanillamnist.nn.optimizer.StochasticGradientDescent>`
    """

    INPUT_SHAPE = (16, 16, 1)

    def __init__(self, weights_path=None, session_path=None):
        super().__init__()

        self.model_path = None
        self.session_path = session_path # directory for training artifacts

        self.weights_path = weights_path
        self.weights_initialized = False

        # layer 1
        self.conv1 = Conv(5, 5, 1, 12, 2, -1.0, 2) # feature maps of 8x8
    
        # layer2: overlapping block sparse structure
        self.conv2_1 = Conv(5, 5, 8, 4, 2, -1.0, 2, input_indices=[0,1,2,3,4,5,6,7]) # feature maps of 4x4
        self.conv2_2 = Conv(5, 5, 8, 4, 2, -1.0, 2, input_indices=[4,5,6,7,8,9,10,11]) # feature maps of 4x4
        self.conv2_3 = Conv(5, 5, 8, 4, 2, -1.0, 2, input_indices=[0,1,2,3,8,9,10,11]) # feature maps of 4x4

        # layer 3    
        self.fc1 = FC(192, 30)

        # output layer
        self.fc2 = FC(30, 10)
        
        # activation functions
        self.tanh = TanH(A=1, S=1)

        self.loss_ = loss.MeanSquaredError()
        self.optimizer_ = None

        # versioning metadata
        self.metadata = {
            "epochs": 0,
            "trainAccuracy": 0.,
            "trainAvgLoss": 0.,
            "testAccuracy": 0.,
            "testAvgLoss": 0.
        }

        self.train_monitor = None

    def __repr__(self):
        return "LeNet1()"

    @staticmethod
    def preprocess(image):
        """Prepare raw image for being passed through this network.

        Convert to grayscale if needed, resize, normalize pixel values.

        Args:
            image (PIL.Image): Input image.

        Returns:
            np.ndarray: Preprocessed image.
        """
        logger.debug(f"raw image object: {image}")
        # enforce grayscale
        grayscale = image.convert('L')
        # resize to 16x16
        resized = grayscale.resize((16, 16), Image.Resampling.BILINEAR)
        logger.debug(f"grayscale, resized image object: {resized}")
        # normalize pixel values to [-1,1]
        resized_np = np.array(resized)
        resized_np = (resized_np - 127.5) / 127.5
        resized_np = resized_np.reshape(16, 16, 1)  # add channel dimension
        return resized_np

    def count_parameters(self):
        """
        Traverse the network by a forward pass, and create a report of the number of free parameters at each layer.
        
        Returns:
            dict: Mapping from layer names to number of parameters.
        """
        NetworkStateManager.set(State.COUNT)
        report = dict()
        total_params = 0
        prev_out_shape = LeNet1.INPUT_SHAPE
        for layer_idx, (out_shape, num_params) in enumerate(self.forward(self.INPUT_SHAPE)):
            report[f"Layer{layer_idx+1}"] = dict(input_shape=prev_out_shape, output_shape=out_shape, num_parameters=num_params)
            total_params += num_params
            prev_out_shape = out_shape
        report["TotalParameters"] = total_params
        return report

    def init_weights(self, path=None):
        """Creates the weight tensors. If path to an input file is given, loads weights from there. Else, initializes randomly."""
        NetworkStateManager.set(State.INIT)
        if path:
            logger.info(f"loaded weights from: {path}")
            raise NotImplementedError # loading is done from pickle (.pkl) files for now which loades an entire LeNet1 instance
        else:
            self.forward(self.INPUT_SHAPE)
            logger.info(f"weights initialized")
        self.weights_initialized = True

    def inference(self, x):
        if not self.weights_initialized:
            raise RuntimeError("weights not initialized; call init_weights() before inference")
        NetworkStateManager.set(State.INFERENCE)
        return self.forward(x)

    def train(self, train_data, test_data, n_epochs, batch_size, shuffle, frequent_monitor):
        """The training loop.

        Args:
            train_data (tuple(numpy.ndarray, numpy.ndarray)): training dataset
            test_data (tuple(numpy.ndarray, numpy.ndarray)): testing dataset
            n_epochs (int): number of epochs to train for
            batch_size (int): size of each training batch
            shuffle (bool): whether to shuffle training data each epoch
            frequent_monitor (bool): whether to update training monitor frequently within each epoch
        """
        if not self.weights_initialized:
            raise RuntimeError("weights not initialized; call init_weights() before training")
        if not self.optimizer_:
            raise RuntimeError("optimizer not set; set self.optimizer_ before training")
        NetworkStateManager.set(State.TRAIN)
        
        training_params = TrainingParameters(
            n_epochs=n_epochs,
            batch_size=batch_size,
            optimizer=type(self.optimizer_).__name__,
            learning_rate=self.optimizer_.learning_rate,
            shuffle=shuffle,
            prev_model_name=Path(self.model_path).stem if self.model_path else "N/A"
        )
        training_params.save_json(self.session_path / "training_parameters.json")
        logger.info(f"training parameters: {training_params.to_dict()}")

        if not self.train_monitor:
            self.train_monitor = TrainingMonitoring(frequent_monitor)

        n_batches = len(train_data[0]) // batch_size
        for epoch in range(self.metadata["epochs"], self.metadata["epochs"] + n_epochs):
            shuffled_train_data = train_data
            if shuffle:
                indices = np.arange(len(train_data[0]))
                np.random.shuffle(indices)
                shuffled_train_data = (train_data[0][indices], train_data[1][indices])
            cnt_correct_train = 0
            total_loss_train = 0.0
            pbar = tqdm(load_batch(shuffled_train_data, batch_size), total=n_batches, desc=f"Epoch {epoch+1}")
            for batch_nr, batch in enumerate(pbar, 1):
                cnt_correct, loss = self._process_train_batch(batch)
                cnt_correct_train += cnt_correct
                total_loss_train += loss
                avg_loss_train = total_loss_train / batch_nr
                pbar.set_postfix(avg_loss_train=f"{avg_loss_train:.6f}")
                if frequent_monitor:
                    self.train_monitor.add_subepoch(batch_nr / n_batches, avg_loss_train) # train loss updates
            
            train_accuracy = cnt_correct_train / len(train_data[0])
            test_accuracy, avg_loss_test = self._accuracy(test_data, batch_size)

            logger.info(f"epoch={epoch+1:3d} || train_accuracy={train_accuracy*100:.2f}% | train_loss={avg_loss_train:.6f} || test_accuracy= {test_accuracy*100:.2f}% | test_loss={avg_loss_test:.6f}")

            self.train_monitor.add_epoch(train_accuracy, test_accuracy, avg_loss_train, avg_loss_test) # all metrics update
            self.train_monitor.save_plot(self.session_path / "training_monitoring.png")

            self.metadata["epochs"] = epoch + 1
            self.metadata["trainAccuracy"] = train_accuracy
            self.metadata["trainAvgLoss"] = avg_loss_train
            self.metadata["testAccuracy"] = test_accuracy
            self.metadata["testAvgLoss"] = avg_loss_test
            self.save_pickle()


    def _process_train_batch(self, batch):
        """Processes a single training batch: forward pass, loss calculation, backward pass, weights update.
        
        Args:
            batch (tuple(ndarray, ndarray)): numpy arrays of images and labels

        Returns:
            tuple: (number of correct predictions in the batch, mean loss over the batch)
        """
        cnt_correct = 0
        total_loss = 0
        for img, lbl in zip(batch[0], batch[1]):
            out, loss_, loss_grad = self.forward(img, lbl)
            total_loss += loss_
            predicted_label = np.argmax(out)
            cnt_correct += (predicted_label == lbl)
            self.backward(loss_grad)
            self.update(self.optimizer_)
        return cnt_correct, total_loss / len(batch[0])
    
    def _process_test_batch(self, batch):
        """Processes a single testing batch: forward pass and accuracy calculation.
        
        Args:
            batch (tuple(ndarray, ndarray)): numpy arrays of images and labels

        Returns:
            tuple: (number of correct predictions in the batch, mean loss over the batch)
        """
        cnt_correct = 0
        total_loss = 0
        for img, lbl in zip(batch[0], batch[1]):
            out, loss_, _ = self.forward(img, lbl)
            total_loss += loss_
            predicted_label = np.argmax(out)
            cnt_correct += (predicted_label == lbl)
        return cnt_correct, total_loss / len(batch[0])

    def _accuracy(self, test_data, batch_size):
        """Calculates network inference accuracy on a given test dataset.
        
        Args:
            test_data (tuple(np.ndarray, np.ndarray)): numpy arrays of images and labels
            batch_size (int): size of each testing batch

        Returns:
            tuple: (accuracy on the test dataset, average loss on the test dataset)
        """
        accuracy = 0.0
        total_loss = 0.0
        n_batches = len(test_data[0]) // batch_size
        for batch in tqdm(load_batch(test_data, batch_size=batch_size), total=n_batches, desc="Evaluating on test set"):
            cnt_correct, loss_ = self._process_test_batch(batch)
            accuracy += cnt_correct / len(test_data[0])
            total_loss += loss_
        return accuracy, total_loss / n_batches

    def _forward_count(self, x, y=None):
        # hidden layer number 1
        h1 = self.conv1.forward(x)

        # hidden layer number 2
        h2_1 = self.conv2_1.forward(h1[0])
        h2_2 = self.conv2_2.forward(h1[0])
        h2_3 = self.conv2_3.forward(h1[0])
        logger.debug(f"h2_1={h2_1}, h2_2={h2_2}, h2_3={h2_3}")
        h2 = (
            (h2_1[0][0], h2_1[0][1], h2_1[0][2] + h2_2[0][2] + h2_3[0][2]), 
            h2_1[1] + h2_2[1] + h2_3[1]
        )

        # hidden layer number 3
        h2_flat = (h2[0][0] * h2[0][1] * h2[0][2],) # flatten
        h3 = self.fc1.forward(h2_flat)

        # output layer
        out = self.fc2.forward(h3[0])

        return (h1, h2, h3, out)

    def _forward_init(self, x, y=None):
        # hidden layer number 1
        h1 = self.conv1.forward(x)

        # hidden layer number 2
        h2_1 = self.conv2_1.forward(h1)
        h2_2 = self.conv2_2.forward(h1)
        h2_3 = self.conv2_3.forward(h1)
        logger.debug(f"h2_1={h2_1}, h2_2={h2_2}, h2_3={h2_3}")
        h2 = (h2_1[0], h2_1[1], h2_1[2] + h2_2[2] + h2_3[2])

        # hidden layer number 3
        h2_flat = (h2[0] * h2[1] * h2[2],) # flatten
        h3 = self.fc1.forward(h2_flat)

        # output layer
        _ = self.fc2.forward(h3)
        self.fc2.bias = -np.ones((self.fc2.output_dim,))  # have a bias towards -1, since all except one neuron in the target layer will equal to -1

    def _forward_inference(self, x, y=None):
        if x.shape != LeNet1.INPUT_SHAPE:
            raise ValueError(f"Invalid input shape: expected {LeNet1.INPUT_SHAPE}, got {x.shape}")

        # hidden layer number 1
        h1 = self.conv1.forward(x)
        h1 = self.tanh.apply(h1)

        # hidden layer number 2
        h2_1 = self.conv2_1.forward(h1) # 4x4x4
        h2_2 = self.conv2_2.forward(h1) # 4x4x4
        h2_3 = self.conv2_3.forward(h1) # 4x4x4
        h2 = np.concatenate((h2_1, h2_2, h2_3), axis=2)  # 4x4x12
        h2 = self.tanh.apply(h2)

        # hidden layer number 3
        h3 = self.fc1.forward(h2.flatten())
        h3 = self.tanh.apply(h3)

        # output layer
        out = self.fc2.forward(h3)
        out = self.tanh.apply(out)

        return out

    def _forward_train(self, x, y=None):
        if x.shape != LeNet1.INPUT_SHAPE:
            raise ValueError(f"Invalid input shape: expected {LeNet1.INPUT_SHAPE}, got {x.shape}")
        if y is None:
            raise ValueError("target label 'y' must be provided in TRAIN state")

        # hidden layer number 1
        self.h1 = self.conv1.forward(x)        # pre-activations
        self.h1_act = self.tanh.apply(self.h1) # activations

        # hidden layer number 2
        h2_1 = self.conv2_1.forward(self.h1_act) # 4x4x4
        h2_2 = self.conv2_2.forward(self.h1_act) # 4x4x4
        h2_3 = self.conv2_3.forward(self.h1_act) # 4x4x4
        self.h2 = np.concatenate((h2_1, h2_2, h2_3), axis=2)  # 4x4x12
        self.h2_act = self.tanh.apply(self.h2)

        # hidden layer number 3
        self.h3 = self.fc1.forward(self.h2_act.flatten())
        self.h3_act = self.tanh.apply(self.h3)

        # output layer
        self.out = self.fc2.forward(self.h3_act)
        self.out_act = self.tanh.apply(self.out)

        # define target output values with bipolar encoding: correct class = 1 | all other classes = -1
        #   stay within the quasilinear range of the sigmoid: x=[-1,1]
        ground_truth_vec = -np.ones((self.out_act.shape[0],))
        ground_truth_vec[y] = 1.0
        
        loss_val, loss_grad = self.loss_.eval(self.out_act, ground_truth_vec), self.loss_.grad(self.out_act, ground_truth_vec)
        logger.debug(f"output_activations={self.out_act.flatten()}  loss={loss_val}  loss_grad=ndarray(shape={loss_grad.shape})")

        return (self.out_act, loss_val, loss_grad)

    def _backward(self, gradient):
        # `gradient` argument is the gradient of the loss w.r.t output layer activations

        g_out = gradient @ np.diag(self.tanh.grad(self.out)) # gradient of loss w.r.t output layer pre-activations

        g_h3_act = self.fc2.backward(g_out)
        g_h3 = g_h3_act @ np.diag(self.tanh.grad(self.h3))

        g_h2_act = self.fc1.backward(g_h3)
        g_h2 = g_h2_act @ np.diag(self.tanh.grad(self.h2.flatten()))

        g_h2 = g_h2.reshape(self.h2.shape)  # reshape to feature map dimensions
        g_h1_act = (
            self.conv2_1.backward(g_h2[:, :, 0:4])
            + self.conv2_2.backward(g_h2[:, :, 4:8])
            + self.conv2_3.backward(g_h2[:, :, 8:12])
        )
        g_h1 = g_h1_act * self.tanh.grad(self.h1.flatten()).reshape(self.h1_act.shape)

        g_input = self.conv1.backward(g_h1)
        logger.debug(f"g_input.shape={g_input.shape}")
    
    def update(self, optimizer_):
        self.conv1.update(optimizer_)
        self.conv2_1.update(optimizer_)
        self.conv2_2.update(optimizer_)
        self.conv2_3.update(optimizer_)
        self.fc1.update(optimizer_)
        self.fc2.update(optimizer_)

    def fan_in(self):
        raise NotImplementedError
    
    def output_shape_from_raw_input(self, x):
        raise NotImplementedError
    
    def save_pickle(self):
        """Dumps the model to a pickle file in the predefined 'models' directory."""
        session_id = self.session_path.name
        metadata_str_list = []
        for key, value in self.metadata.items():
            if isinstance(value, float):
                value_str = f"{value:.6f}"
            else:
                value_str = str(value)
            metadata_str_list.append(f"{key}{value_str}")
        metadata_str = "_".join(metadata_str_list)
        model_name = f"lenet1_{session_id}_{metadata_str}.pkl"
        path = self.session_path / model_name
        with open(path, 'wb') as f:
            pickle.dump(self, f)
        logger.info(f"model saved to: {path}")

    @classmethod
    def from_pickle(cls, model_path, session_path=None):
        """
        Args:
            model_path (str or Path): Path to the pickle file containing the saved model.
            session_path (Path, optional): Path to the directory where training artifacts are saved.
        """
        with open(model_path, 'rb') as f:
            obj = pickle.load(f)

        obj.model_path = model_path
        obj.session_path = session_path

        logger.info(f"loaded model from: {obj.model_path}")
        logger.info(f"training session path: {obj.session_path}")

        return obj
        
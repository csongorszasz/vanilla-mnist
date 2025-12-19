import pandas as pd
import numpy as np
from PIL import Image, ImageDraw
from io import BytesIO
import tkinter as tk
import click
import random
from vanillamnist.nn.lenet1 import LeNet1
from . import dataset
from loguru import logger
import sys
from tqdm import tqdm
from vanillamnist.nn.optimizer import StochasticGradientDescent
from vanillamnist import MODELS_DIR, BEST_MODEL_PATH
from datetime import datetime
from .canvas import Canvas
import copy

# Set log level
logger.remove()
logger.add(sys.stdout, level="INFO")

@click.group()
def main():
    """Digit classification.
    
    The implemented model architecture is the LeNet-1 convolutional neural network (1989),
    trained on the MNIST dataset, consisting of 50000 train and 10000 test images.

    Note for drawing mode:

        You may encounter incorrect classifications for seemingly obvious cases,
        which may stem from the underrepresentedness of particular writing styles
        in the training set. However, the model is capable of recognizing patterns
        in fragmented or noisy images which shows its generalization ability.
    """
    pass

def _load_random_sample():
    split = random.choice(list(dataset.splits))
    df = pd.read_parquet(dataset.splits[split])
    row = df.sample()
    img_bytes = row.iloc[0].image["bytes"]

    label_width = 15 # printed text column width
    label = row.iloc[0].label # ground truth
    click.echo(f"{'Split:':<{label_width}} {split}")
    click.echo(f"{'Item no:':<{label_width}} {row.index[0]}/{df.shape[0]}")
    click.echo(f"{'Label:':<{label_width}} {label}")

    img_pil = Image.open(BytesIO(img_bytes))
    click.echo("-" * 10)
    click.echo("Image info:")
    click.echo(f"  Format: {img_pil.format}")
    click.echo(f"  Size: {img_pil.size}")
    mode = img_pil.mode
    mode_descriptions = {
        "L": "Grayscale (8-bit)",
    }
    mode_desc = mode_descriptions.get(mode, None)
    if mode_desc:
        click.echo(f"  Mode: {mode} ({mode_desc})")
    else:
        click.echo(f"  Mode: {mode}")
    click.echo("-" * 10)
    img_pil.show()

    return img_pil, label

@main.command()
def rand():
    """Run inference on a random image.
    
    Selects a random datapoint from the dataset and predicts the digit it represents using the best available model.
    """
    img_pil, label = _load_random_sample()
    img_preprocessed = LeNet1.preprocess(img_pil)
    img_pil.close()
    if BEST_MODEL_PATH and BEST_MODEL_PATH.exists():
        net = LeNet1.from_pickle(BEST_MODEL_PATH)
        click.echo(f"Loaded model from: {BEST_MODEL_PATH}")
    else:
        net = LeNet1()
        net.init_weights()
        click.echo("No pretrained model found, using random weights.")
    out = net.inference(img_preprocessed)
    click.echo("Network output activations:\n--")
    click.echo("\n".join(f"{i} : {float(activation):.6f}" for i, activation in enumerate(out)))
    predicted_class = np.argmax(out)
    click.echo(f"--\nPredicted class: {predicted_class}")
    click.echo(f"Ground truth:    {label}")
    loss = net.loss_.eval(out, np.eye(10)[label] * 4 - 2)  # target in quasilinear range of sigmoid
    click.echo(f"Loss ({net.loss_}): {loss:.6f}")

@main.command()
@click.option("--model-path", type=click.Path(), help="Path to load a model from.", default=None)
@click.option("--n-epochs", type=int, default=1000, help="Number of training epochs. Force stop with Ctrl+C.")
@click.option("--batch-size", type=int, default=1)
@click.option("--optimizer", type=click.Choice(["sgd"]), default="sgd")
@click.option("--learning-rate", type=float, default=0.01)
@click.option("--hypersweep", is_flag=True, default=False, help="Perform hyperparameter sweep over learning rates.")
@click.option("--shuffle", is_flag=True, default=False, help="Shuffle training data each epoch.")
@click.option("--test", is_flag=True, default=False, help="Run with reduced dataset size.")
@click.option("--frequent-monitor", is_flag=True, default=False, help="Enable frequent train loss plot updates during training.")
def train(model_path, n_epochs, batch_size, optimizer, learning_rate, hypersweep, shuffle, test, frequent_monitor):
    """Train a LeNet-1 model on the MNIST dataset."""
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_path = MODELS_DIR / session_id
    session_path.mkdir(parents=True, exist_ok=True)
    log_file_path = session_path / "training.log"
    logger.add(log_file_path, level="INFO")

    if not all(path.exists() for path in dataset.splits_preprocessed.values()):
        _preprocess()
    train_data = dataset.load_dataset(dataset.splits_preprocessed["train"])
    test_data = dataset.load_dataset(dataset.splits_preprocessed["test"])

    if not model_path:
        net = LeNet1(session_path=session_path)
        net.init_weights() # random weights
    else:
        net = LeNet1.from_pickle(model_path=model_path, session_path=session_path)
    optimizers = {
        "sgd": StochasticGradientDescent(learning_rate)
    }
    net.optimizer_ = optimizers[optimizer]
    if hypersweep:
        _hypersweep(net, train_data, test_data)
        return
    
    # start the training loop
    if test:
        reduced_size = 10
        net.train(
            (train_data[0][:reduced_size], train_data[1][:reduced_size]),
            (test_data[0][:reduced_size], test_data[1][:reduced_size]),
            n_epochs=n_epochs,
            batch_size=batch_size,
            shuffle=shuffle,
            frequent_monitor=frequent_monitor
        )
    else:
        net.train(
            train_data,
            test_data,
            n_epochs=n_epochs,
            batch_size=batch_size,
            shuffle=shuffle,
            frequent_monitor=frequent_monitor
        )

def _hypersweep(net, train_data, test_data):
    learning_rates = np.linspace(0.01, 0.2, num=10)
    subset_size = 1000
    train_data_sub = (train_data[0][:subset_size], train_data[1][:subset_size])
    test_data_sub = (test_data[0][:subset_size], test_data[1][:subset_size])
    results = {}
    initial_state = copy.deepcopy(net)
    for lr in learning_rates:
        click.echo(f"current learning rate: {lr}")
        net = copy.deepcopy(initial_state)
        net.optimizer_.learning_rate = lr
        net.train(
            train_data_sub,
            test_data_sub,
            n_epochs=5,
            batch_size=1,
            shuffle=False,
            frequent_monitor=False
        )
        test_acc, _ = net._accuracy(test_data_sub, 1)
        results[lr] = test_acc
        click.echo(f"test accuracy: {test_acc:.3f}")
    click.echo("\nHyperparameter sweep results:")
    for lr, acc in sorted(results.items()):
        click.echo(f"  Learning rate: {lr:7.4f} => Test accuracy: {acc:.4f}")    

def _preprocess():
    """Preprocesses all data splits and saves them for later use."""
    for split in dataset.splits:
        df_input = pd.read_parquet(dataset.splits[split])
        images = []
        labels = []
        for _, row in tqdm(df_input.iterrows(), total=df_input.shape[0], desc=f"Preprocessing {split} set"):
            img_bytes = row.image["bytes"]
            label = row.label
            img_pil = Image.open(BytesIO(img_bytes))
            img_preprocessed = LeNet1.preprocess(img_pil)
            images.append(img_preprocessed)
            labels.append(label)
            img_pil.close()
        out_path = dataset.splits_preprocessed[split]
        np.savez_compressed(out_path, images=np.array(images), labels=np.array(labels))
        click.echo(f"Saved to: {out_path}")

@main.command()
@click.option("--model-path", 
              type=click.Path(), 
              help="Path to .pkl file. If not specified, the best available model is loaded.", 
              default=None)
@click.option("--debug", is_flag=True, default=False, help="Enable debug mode. Displays the preprocessed image.")
def draw(model_path, debug):
    """Draw on a canvas and see how the model reacts."""
    root = tk.Tk()
    root.title("LeNet-1")
    app = Canvas(root, model_path=model_path, debug=debug)
    root.mainloop()

if __name__ == "__main__":
    main()
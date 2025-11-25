import pandas as pd
import numpy as np
from PIL import Image
from io import BytesIO
import click
import random
from vanillamnist.nn.lenet1 import LeNet1
from . import dataset
from loguru import logger
import sys

# Set log level
logger.remove()
logger.add(sys.stdout, level="DEBUG")

@click.group()
def main():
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

@main.command(help="Inspect a randomly selected datapoint from the dataset.")
def inspectrand():
    _load_random_sample()

@main.command(help="Run inference on a random sample from the dataset.")
def test_inference():
    img_pil, label = _load_random_sample()
    img_preprocessed = LeNet1.preprocess(img_pil)
    img_pil.close()
    net = LeNet1()
    net.init_weights()
    out = net.inference(img_preprocessed)
    click.echo("Network output activations:")
    click.echo(out)
    predicted_class = np.argmax(out)
    click.echo(f"Predicted class: {predicted_class}")

@main.command()
def train():
    """
    for epoch in range(n_epochs):
        shuffle_train_data()
        for sample in train_data:
            # forward pass with sample
            # calculate loss
            # backward pass
            # update weigths
        # calculate error rates on both train and test set
    """
    raise NotImplementedError

@main.command()
def draw():
    """
    # GUI canvas for drawing
    # run inference in a loop as the user is drawing on it
    # show real-time inference information (e.g.: output layer activations; feature maps)
    """
    raise NotImplementedError

if __name__ == "__main__":
    main()
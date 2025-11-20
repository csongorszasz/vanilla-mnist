import pandas as pd
from pathlib import Path
from PIL import Image
from io import BytesIO
import click
import random
from vanillamnist.nn.lenet1 import LeNet1

DATA_DIR = Path("mnist")
splits = {
    "train": DATA_DIR / "train-00000-of-00001.parquet",
    "test":  DATA_DIR / "test-00000-of-00001.parquet"
}

@click.group()
def main():
    pass

@main.command(help="Inspect a randomly selected datapoint from the dataset.")
def inspectrand():
    split = random.choice(list(splits))
    df = pd.read_parquet(splits[split])
    row = df.sample()
    img_bytes = row.iloc[0].image["bytes"]

    label_width = 15
    click.echo(f"{'Split:':<{label_width}} {split}")
    click.echo(f"{'Item no:':<{label_width}} {row.index[0]}/{df.shape[0]}")
    click.echo(f"{'Label:':<{label_width}} {row.iloc[0].label}")

    with Image.open(BytesIO(img_bytes)) as img_pil:
        img_pil.show()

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

def inference(image, label=None):
    """
    # forward pass with input image
    # return output activations
    """
    raise NotImplementedError
    
    net = LeNet1()
    out = net.forward(image)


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
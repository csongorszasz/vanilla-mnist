import pandas as pd
from pathlib import Path
from PIL import Image
from io import BytesIO
import click
import random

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
    pass

if __name__ == "__main__":
    main()
from pathlib import Path
import pandas as pd

DATA_DIR = Path("mnist")
splits = {
    "train": DATA_DIR / "train-00000-of-00001.parquet",
    "test":  DATA_DIR / "test-00000-of-00001.parquet"
}
splits_preprocessed = {
    "train": DATA_DIR / "train_preprocessed.parquet",
    "test":  DATA_DIR / "test_preprocessed.parquet"
}

def load_dataset(path):
    """Returns a Pandas DataFrame object."""
    return pd.read_parquet(path)

def load_batch(data, batch_size):
    """Yields Pandas DataFrame objects which are subsets of the input dataset."""
    for i in range(0, len(data), batch_size):
        batch = data[i:i + batch_size]
        batch.loc[:, "image"] = batch["image"].map(deflatten_image)
        yield batch

def deflatten_image(img):
    return img.reshape(16, 16, 1)
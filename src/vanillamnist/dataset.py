from pathlib import Path
import numpy as np

DATA_DIR = Path("mnist")
splits = {
    "train": DATA_DIR / "train-00000-of-00001.parquet",
    "test":  DATA_DIR / "test-00000-of-00001.parquet"
}
splits_preprocessed = {
    "train": DATA_DIR / "train_preprocessed.npz",
    "test":  DATA_DIR / "test_preprocessed.npz"
}

def load_dataset(path):
    """Returns images and labels as numpy arrays."""
    data = np.load(path)
    return data['images'], data['labels']

def load_batch(dataset, batch_size):
    """Yields batches of images and labels."""
    images, labels = dataset
    n_samples = len(images)
    for i in range(0, n_samples, batch_size):
        batch_images = images[i:i+batch_size]
        batch_labels = labels[i:i+batch_size]
        yield batch_images, batch_labels
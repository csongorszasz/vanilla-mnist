from pathlib import Path

DATA_DIR = Path("mnist")
splits = {
    "train": DATA_DIR / "train-00000-of-00001.parquet",
    "test":  DATA_DIR / "test-00000-of-00001.parquet"
}

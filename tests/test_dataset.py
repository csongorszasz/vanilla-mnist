import pytest
from vanillamnist import dataset
import pandas as pd

class TestDataset:
    @pytest.fixture
    def train_data(self):
        return dataset.load_dataset(dataset.splits_preprocessed["train"])
    
    @pytest.fixture
    def test_data(self):
        return dataset.load_dataset(dataset.splits_preprocessed["test"])

    @pytest.mark.parametrize("batch_size", [1, 8, 256, 2048])
    def test_one_batch_loaded_with_deflattened_images(self, train_data, batch_size):
        batch = next(dataset.load_batch(train_data, batch_size))
        for _, sample in batch.iterrows():
            img = sample.image
            assert img.shape == (16, 16, 1)

    def test_all_train_batches_loaded(self, train_data):
        batch_size = 16
        total_samples = 0
        for batch in dataset.load_batch(train_data, batch_size):
            total_samples += len(batch)
        assert total_samples == len(train_data)

    def test_all_test_batches_loaded(self, test_data):
        batch_size = 16
        total_samples = 0
        for batch in dataset.load_batch(test_data, batch_size):
            total_samples += len(batch)
        assert total_samples == len(test_data)

    def test_batch_is_dataframe(self, train_data):
        batch_size = 32
        batch = next(dataset.load_batch(train_data, batch_size))
        assert isinstance(batch, pd.DataFrame)

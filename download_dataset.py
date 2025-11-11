from datasets import load_dataset
from huggingface_hub import hf_hub_download

hf_hub_download(repo_id="ylecun/mnist", repo_type="dataset", filename="mnist/train-00000-of-00001.parquet", local_dir=".")
hf_hub_download(repo_id="ylecun/mnist", repo_type="dataset", filename="mnist/test-00000-of-00001.parquet", local_dir=".")
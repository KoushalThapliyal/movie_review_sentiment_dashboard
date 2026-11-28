"""IMDb dataset acquisition and validation."""
from pathlib import Path
import pandas as pd

def load_imdb_dataset():
    """Load the public IMDb Large Movie Review Dataset using Hugging Face Datasets."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install project dependencies: pip install -r requirements.txt") from exc
    dataset = load_dataset("stanfordnlp/imdb")
    train = pd.DataFrame(dataset["train"])[["text", "label"]]
    test = pd.DataFrame(dataset["test"])[["text", "label"]]
    unsup = pd.DataFrame(dataset["unsupervised"])[["text"]]
    train = train.rename(columns={"text":"review", "label":"label"})
    test = test.rename(columns={"text":"review", "label":"label"})
    train["sentiment"] = train["label"].map({0:"negative",1:"positive"})
    test["sentiment"] = test["label"].map({0:"negative",1:"positive"})
    return train[["review","label","sentiment"]], test[["review","label","sentiment"]], unsup

def save_dataset(train, test, output_dir="data/processed"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out/"imdb_train.csv", index=False)
    test.to_csv(out/"imdb_test.csv", index=False)
    return out

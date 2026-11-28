# Dataset

The project downloads the IMDb Large Movie Review Dataset using Hugging Face Datasets (`stanfordnlp/imdb`) when `python -m src.train_classical` is run.

Original dataset reference:
- Andrew L. Maas et al. (2011), *Learning Word Vectors for Sentiment Analysis*, ACL.
- Dataset page: https://huggingface.co/datasets/stanfordnlp/imdb
- Original project page: https://ai.stanford.edu/~amaas/data/sentiment/

Expected labelled splits: 25,000 train and 25,000 test records. Labels: 0 negative, 1 positive.
Raw data is cached by Hugging Face; project CSV copies are written to `data/processed/`.

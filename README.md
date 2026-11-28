# Movie Review Sentiment Analysis and Visualization Dashboard

An end-to-end NLP capstone implementation for **ETMMTI303 – Language Technologies and Text Intelligence**.

## What it does

- Classifies movie reviews as Positive or Negative.
- Trains and compares two classical pipelines:
  - Bag of Words + Multinomial Naive Bayes
  - TF-IDF + Logistic Regression
- Uses a pretrained DistilBERT sentiment classifier for transformer-based inference.
- Reports accuracy, precision, recall and F1-score.
- Saves a confusion matrix, classification report and misclassified examples.
- Provides a Streamlit dashboard for single reviews, CSV batch predictions, sentiment distributions and model evaluation.

## Dataset

**IMDb Large Movie Review Dataset** (Maas et al., 2011), obtained through Hugging Face Datasets using `stanfordnlp/imdb`.

- 25,000 labelled training reviews
- 25,000 labelled test reviews
- 50,000 additional unlabelled reviews
- Binary labels: 0 = negative, 1 = positive

The project uses the labelled train and test splits. The unlabelled split is not used for supervised training. Dataset is downloaded on first training run and cached by Hugging Face Datasets. See `data/README.md`.

## Folder structure

```text
movie_review_sentiment_dashboard/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── README.md
│   └── processed/                 # Created after dataset download
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── preprocessing.py
│   ├── train_classical.py
│   ├── predict.py
│   └── evaluate_transformer.py
├── artifacts/                     # Trained models and evaluation outputs
├── docs/
│   ├── project_report.md
│   └── architecture.mmd
└── tests/
    └── test_preprocessing.py
```

## Windows setup (PowerShell)

Open PowerShell in the project folder:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this once in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## Step 1 — Train classical models

```powershell
python -m src.train_classical
```

This downloads the IMDb dataset, preprocesses text through the vectorizer tokenizer, trains both models and saves outputs in `artifacts/`.

For a quick smoke test before full training:

```powershell
python -m src.train_classical --max-train 3000 --max-test 1000
```

The quick run is only a development check. Use the full dataset for final reported results.

## Step 2 — Launch dashboard

```powershell
streamlit run app.py
```

Open the local URL printed in the terminal (normally `http://localhost:8501`).

## Step 3 — Evaluate DistilBERT (optional but recommended)

```powershell
python -m src.evaluate_transformer --samples 500
```

The script evaluates the pretrained DistilBERT SST-2 model on a reproducible sample from the IMDb held-out test split. It downloads model weights on first run. Increase `--samples` for a more stable comparison if your hardware permits.

## Input CSV format

For batch prediction, upload a CSV with a `review` or `text` column:

```csv
review
"The film was funny, moving and beautifully acted."
"The plot was dull and the acting was unconvincing."
```

For the audience distribution chart, upload a labelled CSV with a `sentiment` column. Accepted values include `positive`/`negative` or `1`/`0`.

## Important methodology notes

1. Negation terms (`not`, `no`, `nor`, `never`) are deliberately retained during stop-word removal because they change sentiment.
2. The TF-IDF and BoW vectorizers share a consistent tokenizer and lemmatization function.
3. The held-out test split is not used to fit the models.
4. DistilBERT is a pretrained SST-2 classifier, not a transformer fine-tuned on the IMDb training split. The optional evaluation script measures its actual performance on a sample of the IMDb test split. Do not claim it is better unless your metrics show that.
5. Confidence is the model's maximum class probability. It is not a guarantee that a prediction is correct.
6. The dashboard's sample reviews are illustrative, not real dataset statistics.

## Troubleshooting

- **Dataset download fails:** check internet connectivity and retry `python -m src.train_classical`.
- **NLTK resource error:** the preprocessing helper attempts to download stopwords and WordNet automatically. If needed, run:
  ```powershell
  python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
  ```
- **No trained model:** run the training command before choosing Logistic Regression in the dashboard.
- **Torch installation issue:** install the PyTorch build suitable for your operating system from the official PyTorch installation selector, then rerun `pip install transformers accelerate`.
- **Memory constraints:** use the quick training flags for development, then train on the full dataset for final submission.

## Academic integrity and reproducibility

Understand each module and be prepared to explain it. Record the actual metrics produced by your own run in the report. Do not copy illustrative values or claim results that have not been generated. Team members should personalize the UI, conduct their own error analysis and document their own experiments.

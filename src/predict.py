"""Prediction wrapper for the trained classical model and pretrained DistilBERT."""
from pathlib import Path
import joblib
import numpy as np

class SentimentPredictor:
    def __init__(self, artifacts_dir):
        self.artifacts_dir = Path(artifacts_dir)
        self.model = None
        self.model_name = None
        for filename, label in [
            ("logistic_regression_tfidf.joblib","Logistic Regression (TF-IDF)"),
            ("naive_bayes_bow.joblib","Naive Bayes (BoW)")
        ]:
            path = self.artifacts_dir / filename
            if path.exists():
                self.model = joblib.load(path)
                self.model_name = label
                break

    @property
    def classical_available(self):
        return self.model is not None

    def _format(self, positive, negative, model):
        positive, negative = float(positive), float(negative)
        sentiment = "Positive" if positive >= negative else "Negative"
        return {"sentiment":sentiment, "confidence":max(positive,negative),
                "positive_score":positive, "negative_score":negative, "model":model}

    def predict_classical(self, text):
        if self.model is None:
            raise RuntimeError("No trained classical model. Run: python -m src.train_classical")
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba([text])[0]
            classes = list(self.model.classes_)
            positive = float(probs[classes.index(1)])
            negative = float(probs[classes.index(0)])
        else:
            pred = int(self.model.predict([text])[0])
            positive, negative = (1.0,0.0) if pred == 1 else (0.0,1.0)
        return self._format(positive,negative,self.model_name)

    def predict_transformer(self, text):
        try:
            from transformers import pipeline
        except ImportError as exc:
            raise RuntimeError("Install transformers and torch from requirements.txt") from exc
        if not hasattr(self, "_transformer"):
            self._transformer = pipeline(
                "sentiment-analysis",
                model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
                tokenizer="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
            )
        # The pretrained SST-2 model has a 512-token limit; truncation is explicit.
        result = self._transformer(str(text), truncation=True, max_length=512)[0]
        label = result["label"].upper()
        score = float(result["score"])
        if label in ("POSITIVE","POS"):
            return self._format(score,1-score,"DistilBERT (pretrained SST-2)")
        return self._format(1-score,score,"DistilBERT (pretrained SST-2)")

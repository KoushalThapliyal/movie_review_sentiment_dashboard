"""Optional held-out IMDb evaluation for the pretrained DistilBERT SST-2 classifier."""
import argparse
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from transformers import pipeline
from src.data import load_imdb_dataset

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=500, help="Number of held-out IMDb reviews to evaluate.")
    args = parser.parse_args()
    _, test, _ = load_imdb_dataset()
    test = test.sample(min(args.samples,len(test)), random_state=42)
    clf = pipeline("sentiment-analysis",
                   model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
                   tokenizer="distilbert/distilbert-base-uncased-finetuned-sst-2-english")
    outputs = clf(test.review.astype(str).tolist(), batch_size=16, truncation=True, max_length=512)
    pred = [1 if x["label"].upper() in ("POSITIVE","POS") else 0 for x in outputs]
    y = test.label.astype(int).tolist()
    metrics = {"model":"DistilBERT (pretrained SST-2)", "accuracy":accuracy_score(y,pred),
               "precision":precision_score(y,pred,zero_division=0),
               "recall":recall_score(y,pred,zero_division=0), "f1":f1_score(y,pred,zero_division=0)}
    out = Path("artifacts"); out.mkdir(exist_ok=True)
    pd.DataFrame([metrics]).to_csv(out/"transformer_evaluation_metrics.csv",index=False)
    (out/"transformer_classification_report.txt").write_text(
        classification_report(y,pred,target_names=["Negative","Positive"]),encoding="utf-8")
    print(metrics)

if __name__ == "__main__":
    main()

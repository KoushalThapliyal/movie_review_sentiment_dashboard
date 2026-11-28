"""Train and compare BoW + MultinomialNB and TF-IDF + LogisticRegression."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, confusion_matrix)
from src.data import load_imdb_dataset, save_dataset
from src.preprocessing import tokenize_and_lemmatize

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-train", type=int, default=0, help="Optional training cap for a faster demo; 0 uses all 25,000.")
    parser.add_argument("--max-test", type=int, default=0, help="Optional test cap; 0 uses all 25,000.")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    ART.mkdir(exist_ok=True)
    print("Downloading/loading IMDb dataset...")
    train, test, _ = load_imdb_dataset()
    if args.max_train:
        train = train.sample(min(args.max_train,len(train)), random_state=args.random_state)
    if args.max_test:
        test = test.sample(min(args.max_test,len(test)), random_state=args.random_state)
    save_dataset(train, test)
    X_train, y_train = train.review.astype(str), train.label.astype(int)
    X_test, y_test = test.review.astype(str), test.label.astype(int)

    models = {
        "Naive Bayes (BoW)": Pipeline([
            ("features", CountVectorizer(tokenizer=tokenize_and_lemmatize, token_pattern=None,
                                         lowercase=False, max_features=50000, ngram_range=(1,2))),
            ("classifier", MultinomialNB(alpha=0.5))
        ]),
        "Logistic Regression (TF-IDF)": Pipeline([
            ("features", TfidfVectorizer(tokenizer=tokenize_and_lemmatize, token_pattern=None,
                                         lowercase=False, max_features=60000, ngram_range=(1,2),
                                         sublinear_tf=True, min_df=2, max_df=0.98)),
            ("classifier", LogisticRegression(max_iter=1000, C=2.0, solver="liblinear",
                                               random_state=args.random_state))
        ])
    }
    rows, predictions = [], {}
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        predictions[name] = pred
        rows.append({
            "model": name,
            "accuracy": accuracy_score(y_test,pred),
            "precision": precision_score(y_test,pred,zero_division=0),
            "recall": recall_score(y_test,pred,zero_division=0),
            "f1": f1_score(y_test,pred,zero_division=0)
        })
        safe_name = "naive_bayes_bow" if name.startswith("Naive") else "logistic_regression_tfidf"
        joblib.dump(model, ART/f"{safe_name}.joblib")
        print(rows[-1])
    metrics = pd.DataFrame(rows)
    metrics.to_csv(ART/"evaluation_metrics.csv", index=False)
    best_name = metrics.sort_values("f1", ascending=False).iloc[0]["model"]
    best_pred = predictions[best_name]
    report = classification_report(y_test,best_pred,target_names=["Negative","Positive"],digits=4)
    (ART/"classification_report.txt").write_text(report, encoding="utf-8")
    cm = confusion_matrix(y_test,best_pred,labels=[0,1])
    pd.DataFrame(cm,index=["Actual Negative","Actual Positive"],
                 columns=["Predicted Negative","Predicted Positive"]).to_csv(ART/"confusion_matrix.csv")
    errors = pd.DataFrame({"review":X_test.reset_index(drop=True),
                           "actual":y_test.map({0:"Negative",1:"Positive"}).reset_index(drop=True),
                           "predicted":pd.Series(best_pred).map({0:"Negative",1:"Positive"})})
    errors = errors[errors.actual != errors.predicted]
    errors.head(500).to_csv(ART/"error_analysis.csv", index=False)
    (ART/"training_metadata.json").write_text(json.dumps({
        "dataset":"IMDb Large Movie Review Dataset",
        "train_rows":len(train),"test_rows":len(test),"best_model":best_name,
        "random_state":args.random_state
    },indent=2), encoding="utf-8")
    print("\nTraining complete. Results saved in artifacts/.")
    print(metrics.to_string(index=False))

if __name__ == "__main__":
    main()

# Capstone Presentation Outline
## Movie Review Sentiment Analysis and Visualization Dashboard

Use this as the slide-by-slide structure for the final viva/presentation. Add screenshots and actual results after running the project.

1. **Title** — Project title, course ETMMTI303, team members, department and university.
2. **Problem statement** — Why analysing thousands of movie reviews manually is difficult; users, input and output.
3. **Objectives and scope** — Binary positive/negative sentiment, individual prediction, batch CSV analysis and audience-level charts.
4. **Dataset** — IMDb Large Movie Review Dataset; 25,000 labelled train, 25,000 labelled test, 50,000 unlabelled; labels 0/1; show actual sample records.
5. **System architecture** — Present `architecture.mmd`; explain the path from raw text to dashboard.
6. **Preprocessing** — HTML/URL removal, normalization, tokenization, stop-word handling, preserving negation, lemmatization.
7. **Text representations** — Explain BoW counts, TF-IDF weighting and contextual transformer representations.
8. **Classical models** — Multinomial Naive Bayes with BoW and Logistic Regression with TF-IDF; explain why they are baselines.
9. **Transformer component** — DistilBERT SST-2 pretrained model; clearly state that this implementation uses pretrained inference and does not fine-tune it on IMDb.
10. **Evaluation and comparison** — Insert actual accuracy, precision, recall and F1 from `artifacts/evaluation_metrics.csv`; include optional DistilBERT results if evaluated.
11. **Error analysis** — Show five actual rows from `artifacts/error_analysis.csv`; explain sarcasm, mixed sentiment, negation/context or ambiguous wording.
12. **Dashboard demonstration** — Show single review prediction, confidence score, score distribution, CSV upload, downloadable predictions and evaluation page.
13. **Limitations and future scope** — Binary labels, English-only, sarcasm/context, model transfer and possible IMDb fine-tuning.
14. **Conclusion and references** — Summarize measured findings and cite dataset/model/library sources.

## Viva preparation checklist
- Explain the difference between BoW and TF-IDF.
- Explain Bayes' theorem intuition and Logistic Regression.
- Explain precision, recall, F1 and the confusion matrix.
- Explain why negation words are retained during preprocessing.
- Explain train/test separation and why test data must not be used to fit a model.
- Explain the distinction between a pretrained transformer and a transformer fine-tuned on IMDb.
- Be ready to demonstrate an unseen review and a new CSV file.

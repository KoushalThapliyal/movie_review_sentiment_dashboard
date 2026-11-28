
from pathlib import Path
import sys
import json

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"

sys.path.insert(0, str(ROOT))

from src.predict import SentimentPredictor
from src.preprocessing import clean_text


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Movie Review Sentiment Dashboard",
    page_icon="🎬",
    layout="wide"
)

st.markdown("""
<style>
.main {
    background: #0e1117;
}
.block-container {
    padding-top: 1.8rem;
    max-width: 1450px;
}
.hero {
    padding: 1.4rem 1.6rem;
    border: 1px solid #303846;
    border-radius: 16px;
    background: linear-gradient(115deg,#17243a,#172d35);
}
.hero h1 {
    margin: 0;
    color: #f5f7fb;
}
.hero p {
    color: #c6d2e1;
    margin: .45rem 0 0;
}
.metric-card {
    border: 1px solid #303846;
    border-radius: 12px;
    padding: 14px;
}
</style>
""", unsafe_allow_html=True)


st.markdown("""
<div class="hero">
    <h1>🎬 Movie Review Sentiment Dashboard</h1>
    <p>
        Understand audience opinion using Machine Learning
        and Transformer-based Natural Language Processing.
    </p>
</div>
""", unsafe_allow_html=True)

st.caption(
    "ETMMTI303 | Language Technologies and Text Intelligence | MCA (AI & ML)"
)


# --------------------------------------------------
# LOAD PREDICTION MODELS
# --------------------------------------------------

@st.cache_resource
def load_predictor():
    return SentimentPredictor(ARTIFACTS)


predictor = load_predictor()

model_available = predictor.classical_available


# --------------------------------------------------
# LOAD EVALUATION METRICS
# --------------------------------------------------

@st.cache_data
def load_evaluation_metrics():
    files = [
        ARTIFACTS / "evaluation_metrics.csv",
        ARTIFACTS / "transformer_evaluation_metrics.csv"
    ]

    frames = []

    for file in files:
        if file.exists():
            df = pd.read_csv(file)

            required = {"model", "accuracy", "precision", "recall", "f1"}

            if required.issubset(df.columns):
                frames.append(df)

    if frames:
        return pd.concat(frames, ignore_index=True)

    return pd.DataFrame(
        columns=["model", "accuracy", "precision", "recall", "f1"]
    )


metrics = load_evaluation_metrics()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.header("Dashboard controls")

    model_options = []

    if model_available:
        model_options.append("Logistic Regression (TF-IDF)")

    model_options.append("DistilBERT (pretrained)")

    selected_model = st.selectbox(
        "Prediction model",
        model_options
    )

    st.divider()

    st.info(
        "Classical models are trained using the IMDb dataset. "
        "DistilBERT uses pretrained transformer weights."
    )

    st.caption("Project: Movie Review Sentiment Analysis")


# --------------------------------------------------
# DASHBOARD TABS
# --------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs([
    "🔎 Review analyser",
    "📊 Audience dashboard",
    "📄 Batch CSV analysis",
    "📈 Model evaluation"
])


# --------------------------------------------------
# PREDICTION FUNCTION
# --------------------------------------------------

def get_prediction(text):

    if selected_model.startswith("Logistic"):
        return predictor.predict_classical(text)

    return predictor.predict_transformer(text)


# ==================================================
# TAB 1: REVIEW ANALYSER
# ==================================================

with tab1:

    st.subheader("Analyse an individual movie review")

    review = st.text_area(
        "Paste a movie review",
        height=170,
        placeholder="The movie was beautifully written..."
    )

    if st.button(
        "Analyse review",
        type="primary",
        disabled=not bool(review.strip())
    ):

        with st.spinner("Analysing review..."):

            try:

                result = get_prediction(review)

                positive = result["sentiment"] == "Positive"

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Predicted sentiment",
                    result["sentiment"]
                )

                c2.metric(
                    "Confidence",
                    f'{result["confidence"]:.1%}'
                )

                c3.metric(
                    "Model",
                    result["model"]
                )

                st.progress(float(result["confidence"]))

                st.write("### Processed text preview")

                st.code(
                    clean_text(review)[:700]
                    or "(No tokens after preprocessing)"
                )

                st.write("### Sentiment class scores")

                score_df = pd.DataFrame({
                    "Sentiment": ["Negative", "Positive"],
                    "Score": [
                        result["negative_score"],
                        result["positive_score"]
                    ]
                })

                st.plotly_chart(
                    px.bar(
                        score_df,
                        x="Sentiment",
                        y="Score",
                        color="Sentiment",
                        range_y=[0, 1],
                        text_auto=".1%"
                    ),
                    width="stretch"
                )

                if positive:
                    st.success(
                        "The review is classified as Positive."
                    )
                else:
                    st.warning(
                        "The review is classified as Negative."
                    )

            except Exception as e:

                st.error(f"Prediction failed: {e}")


# ==================================================
# TAB 2: AUDIENCE DASHBOARD
# ==================================================

with tab2:

    st.subheader("Audience opinion overview")

    st.write(
        "Upload a labelled movie review CSV to explore "
        "audience sentiment distribution."
    )

    source = st.file_uploader(
        "Upload labelled CSV",
        type=["csv"],
        key="overview_csv"
    )

    if source:

        try:

            df = pd.read_csv(source)

            if "sentiment" not in df.columns:

                st.error(
                    "CSV must contain a 'sentiment' column."
                )

            elif not ({"review", "text"} & set(df.columns)):

                st.error(
                    "CSV must contain a 'review' or 'text' column."
                )

            else:

                labels = (
                    df["sentiment"]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    .map(
                        lambda x:
                        "Positive"
                        if x in ["positive", "1", "pos"]
                        else (
                            "Negative"
                            if x in ["negative", "0", "neg"]
                            else "Other"
                        )
                    )
                )

                counts = (
                    labels.value_counts()
                    .rename_axis("Sentiment")
                    .reset_index(name="Reviews")
                )

                positive_count = int((labels == "Positive").sum())
                negative_count = int((labels == "Negative").sum())

                c1, c2, c3 = st.columns(3)

                c1.metric("Total reviews", f"{len(df):,}")
                c2.metric("Positive reviews", f"{positive_count:,}")
                c3.metric("Negative reviews", f"{negative_count:,}")

                a, b = st.columns(2)

                a.plotly_chart(
                    px.pie(
                        counts,
                        names="Sentiment",
                        values="Reviews",
                        hole=.45,
                        title="Sentiment distribution"
                    ),
                    width="stretch"
                )

                b.plotly_chart(
                    px.bar(
                        counts,
                        x="Sentiment",
                        y="Reviews",
                        title="Review counts",
                        text_auto=True
                    ),
                    width="stretch"
                )

                st.success("Audience dashboard updated successfully.")

        except Exception as e:

            st.error(f"Could not read CSV: {e}")

    else:

        st.info(
            "Upload a labelled CSV containing review and sentiment columns."
        )


# ==================================================
# TAB 3: BATCH CSV ANALYSIS
# ==================================================

with tab3:

    st.subheader("Analyse multiple movie reviews")

    st.write(
        "Upload a CSV containing a text column named "
        "'review' or 'text'. Sentiment predictions "
        "will be generated automatically."
    )

    batch_file = st.file_uploader(
        "Upload review CSV",
        type=["csv"],
        key="batch_csv"
    )

    if batch_file:

        try:

            batch = pd.read_csv(batch_file)

            text_col = (
                "review"
                if "review" in batch.columns
                else (
                    "text"
                    if "text" in batch.columns
                    else None
                )
            )

            if not text_col:

                st.error(
                    "A 'review' or 'text' column is required."
                )

            elif len(batch) > 5000:

                st.warning(
                    "For responsiveness, upload at most 5,000 reviews."
                )

            elif len(batch) == 0:

                st.warning("The uploaded CSV is empty.")

            elif st.button(
                "Run batch analysis",
                type="primary"
            ):

                results = []

                progress = st.progress(0)

                for i, value in enumerate(
                    batch[text_col].fillna("").astype(str)
                ):

                    if not value.strip():

                        results.append({
                            "sentiment": "Unknown",
                            "confidence": 0.0,
                            "positive_score": 0.0,
                            "negative_score": 0.0
                        })

                    else:

                        results.append(get_prediction(value))

                    progress.progress((i + 1) / len(batch))

                out = pd.concat(
                    [
                        batch.reset_index(drop=True),
                        pd.DataFrame(results)
                    ],
                    axis=1
                )

                st.success("Batch analysis completed.")

                st.dataframe(
                    out,
                    width="stretch"
                )

                counts = (
                    out["sentiment"]
                    .value_counts()
                    .rename_axis("Sentiment")
                    .reset_index(name="Reviews")
                )

                st.plotly_chart(
                    px.pie(
                        counts,
                        names="Sentiment",
                        values="Reviews",
                        hole=.4,
                        title="Predicted sentiment distribution"
                    ),
                    width="stretch"
                )

                st.download_button(
                    "Download predictions CSV",
                    out.to_csv(index=False).encode("utf-8"),
                    "movie_review_predictions.csv",
                    "text/csv",
                    width="stretch"
                )

        except Exception as e:

            st.error(f"Batch analysis failed: {e}")


# ==================================================
# TAB 4: MODEL EVALUATION
# ==================================================

with tab4:

    st.subheader("Machine Learning Model Evaluation")

    st.write(
        "Compare Naive Bayes, Logistic Regression "
        "and DistilBERT using saved evaluation metrics."
    )

    if not metrics.empty:

        # Convert metric values into percentages
        display_metrics = metrics.copy()

        metric_columns = [
            "accuracy",
            "precision",
            "recall",
            "f1"
        ]

        for col in metric_columns:
            display_metrics[col] = (
                display_metrics[col].astype(float) * 100
            )

        # Best measured model
        best = metrics.loc[metrics["accuracy"].idxmax()]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Models evaluated",
            len(metrics)
        )

        c2.metric(
            "Highest measured accuracy",
            f'{best["accuracy"]:.2%}'
        )

        c3.metric(
            "Best measured model",
            best["model"]
        )

        st.divider()

        # Full comparison table
        st.markdown("### Performance comparison")

        table = display_metrics.copy()

        table.columns = [
            "Model",
            "Accuracy (%)",
            "Precision (%)",
            "Recall (%)",
            "F1-score (%)"
        ]

        st.dataframe(
            table.round(2),
            hide_index=True,
            width="stretch"
        )

        # Accuracy comparison
        st.markdown("### Accuracy comparison")

        st.plotly_chart(
            px.bar(
                display_metrics,
                x="model",
                y="accuracy",
                color="model",
                text_auto=".2f",
                title="Accuracy of all evaluated models",
                labels={
                    "model": "Machine Learning Model",
                    "accuracy": "Accuracy (%)"
                }
            ),
            width="stretch"
        )

        # All metric comparison
        st.markdown("### Precision, Recall and F1-score")

        melted = display_metrics.melt(
            id_vars="model",
            value_vars=[
                "precision",
                "recall",
                "f1"
            ],
            var_name="Metric",
            value_name="Score"
        )

        st.plotly_chart(
            px.bar(
                melted,
                x="model",
                y="Score",
                color="Metric",
                barmode="group",
                title="Detailed model performance",
                labels={
                    "model": "Model",
                    "Score": "Performance (%)"
                }
            ),
            width="stretch"
        )

        # Evaluation sample information
        st.markdown("### Evaluation methodology")

        st.info(
            "Naive Bayes and Logistic Regression were evaluated "
            "on 25,000 IMDb test reviews each. DistilBERT was "
            "evaluated on 500 IMDb test reviews. Because the "
            "sample sizes differ, this comparison is preliminary "
            "rather than a controlled benchmark."
        )

        # Confusion matrix
        cm_path = ARTIFACTS / "confusion_matrix.csv"

        if cm_path.exists():

            st.markdown("### Confusion matrix")

            cm = pd.read_csv(
                cm_path,
                index_col=0
            )

            st.plotly_chart(
                px.imshow(
                    cm,
                    text_auto=True,
                    aspect="auto",
                    labels={
                        "x": "Predicted",
                        "y": "Actual",
                        "color": "Count"
                    },
                    title="Best classical model confusion matrix"
                ),
                width="stretch"
            )

        # Classical classification report
        report_path = (
            ARTIFACTS / "classification_report.txt"
        )

        if report_path.exists():

            with st.expander(
                "Classical classification report"
            ):

                st.code(
                    report_path.read_text(
                        encoding="utf-8"
                    )
                )

        # Transformer classification report
        transformer_report = (
            ARTIFACTS /
            "transformer_classification_report.txt"
        )

        if transformer_report.exists():

            with st.expander(
                "DistilBERT classification report"
            ):

                st.code(
                    transformer_report.read_text(
                        encoding="utf-8"
                    )
                )

        # Error analysis
        errors_path = (
            ARTIFACTS / "error_analysis.csv"
        )

        if errors_path.exists():

            with st.expander(
                "Inspect misclassified reviews"
            ):

                errors = pd.read_csv(errors_path)

                st.dataframe(
                    errors.head(100),
                    width="stretch"
                )

    else:

        st.warning(
            "Evaluation files not found. "
            "Run the classical and transformer evaluation scripts first."
        )

    st.caption(
        "Metrics are loaded automatically from the artifacts directory."
    )

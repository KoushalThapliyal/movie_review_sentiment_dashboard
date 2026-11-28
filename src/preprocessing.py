"""Text normalization and tokenization utilities."""
import re
import html
from functools import lru_cache

try:
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
except ImportError:
    stopwords = None
    WordNetLemmatizer = None

@lru_cache(maxsize=1)
def _resources():
    words = set()
    lemmatizer = None
    if stopwords is not None:
        try:
            words = set(stopwords.words("english"))
        except LookupError:
            import nltk
            nltk.download("stopwords", quiet=True)
            words = set(stopwords.words("english"))
    # Keep negation terms: removing them can reverse review meaning.
    words -= {"no", "nor", "not", "never"}
    if WordNetLemmatizer is not None:
        lemmatizer = WordNetLemmatizer()
        try:
            lemmatizer.lemmatize("tests")
        except LookupError:
            import nltk
            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)
    return words, lemmatizer

def clean_text(text):
    """Normalize HTML, URLs, punctuation and whitespace without deleting negation."""
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize_and_lemmatize(text):
    cleaned = clean_text(text)
    stop_words, lemmatizer = _resources()
    tokens = re.findall(r"[a-z]+(?:'[a-z]+)?", cleaned)
    output = []
    for token in tokens:
        if token in stop_words or len(token) < 2:
            continue
        if lemmatizer is not None:
            token = lemmatizer.lemmatize(token)
        output.append(token)
    return output

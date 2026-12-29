"""NLP text cleaning, shared by train.py and app.py."""
import re
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

stemmer = PorterStemmer()
# Keep negations, they change the meaning
STOP_WORDS = ENGLISH_STOP_WORDS - {"not", "no", "never"}


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"^subject:", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)                      # HTML tags
    text = re.sub(r"https?://\S+|www\.\S+", " urltoken ", text)
    text = re.sub(r"\S+@\S+", " emailtoken ", text)
    text = re.sub(r"[$£€₹]", " moneytoken ", text)
    text = re.sub(r"\d+", " numtoken ", text)
    words = re.findall(r"[a-z]+", text)                       # tokenization
    return " ".join(stemmer.stem(w) for w in words
                    if w not in STOP_WORDS and len(w) > 1)    # stemming
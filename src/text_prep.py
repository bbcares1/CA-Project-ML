"""Text preprocessing shared by the notebook and the prediction script (CA Part 3)."""
import re
from functools import lru_cache

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Negations flip the meaning of a review ("not flattering"), so they must NOT be removed as stop words.
NEGATIONS = {"not", "no", "nor", "never", "none", "cannot", "against"}

# Generic stop-word lists also contain words that carry meaning in clothing reviews:
# garment parts (top, bottom, front, back, side), fabric (thin, thick, see-through, full, detail),
# fit and sizing (too, up, down, off, over, under, enough, well made, shows). They are kept as well.
# The list is chosen from domain knowledge, not from the target, so it does not leak label information.
CLOTHING_TERMS = {"top", "bottom", "front", "back", "side", "thin", "thick", "full", "see", "through", "detail", "fill",
                  "show", "too", "up", "down", "off", "over", "under", "enough", "well", "made"}

try:  # NLTK stop words + WordNet lemmatiser, as used in the course demos
    from nltk.corpus import stopwords as _sw
    from nltk.stem import WordNetLemmatizer

    _BASE_STOP = set(_sw.words("english")) | set(ENGLISH_STOP_WORDS)
    _LEMMATIZER = WordNetLemmatizer()
    _LEMMATIZER.lemmatize("dresses")  # fails early if the WordNet data is missing
    NLTK_AVAILABLE = True
except Exception:  # fall back to scikit-learn's list without lemmatisation
    _BASE_STOP = set(ENGLISH_STOP_WORDS)
    _LEMMATIZER = None
    NLTK_AVAILABLE = False

STOP_WORDS = frozenset(w for w in _BASE_STOP if w not in NEGATIONS | CLOTHING_TERMS and "'" not in w)


@lru_cache(maxsize=None)
def _lemma(word: str) -> str:
    return _LEMMATIZER.lemmatize(word) if _LEMMATIZER is not None else word


def clean_text(text: str, lemmatize: bool = True) -> str:
    """Lower-case, expand "n't", keep letters only, remove stop words (keeping negations and clothing terms), lemmatise."""
    text = str(text).lower().replace("’", "'")
    text = text.replace("can't", "can not").replace("won't", "will not").replace("n't", " not")
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [w for w in text.split() if len(w) > 1 and w not in STOP_WORDS]
    if lemmatize:
        tokens = [_lemma(w) for w in tokens]
    return " ".join(tokens)


def preprocess_texts(texts):
    """Vectorised wrapper usable inside a scikit-learn Pipeline (FunctionTransformer)."""
    return pd.Series(list(texts)).astype(str).map(clean_text).values


def build_document(df: pd.DataFrame) -> pd.Series:
    """Combine title and body into one document per review."""
    return (df["Title"].fillna("") + ". " + df["Review Text"].fillna("")).str.strip(". ")

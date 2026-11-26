"""Score new reviews with the saved recommendation model.

Usage (from the project root):
    python predict.py "The fabric is see-through and it runs small."
    python predict.py "Love it!" "Not flattering at all, returning it."
    python predict.py --file my_reviews.txt        # one review per line
"""
import argparse
import json
import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import MODEL_PATH, MODEL_META_PATH  # noqa: E402
# The saved pipeline calls `preprocess_texts`, which the notebook defines at top level (__main__).
# Importing it here, in this script's __main__, lets joblib find it when loading the model.
from src.text_prep import preprocess_texts  # noqa: E402,F401


def main():
    parser = argparse.ArgumentParser(description="Predict whether a customer would recommend a product from review text.")
    parser.add_argument("reviews", nargs="*", help="review text(s)")
    parser.add_argument("--file", help="text file with one review per line")
    args = parser.parse_args()

    texts = list(args.reviews)
    if args.file:
        texts += [line.strip() for line in Path(args.file).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not texts:
        parser.error("give at least one review, or --file")
    if not MODEL_PATH.exists():
        sys.exit(f"Model not found at {MODEL_PATH}. Run the notebook first (section 4.9 saves the model).")

    model = joblib.load(MODEL_PATH)
    threshold = json.loads(MODEL_META_PATH.read_text())["threshold"]
    for text, p in zip(texts, model.predict_proba(texts)[:, 1]):
        label = "NOT recommended" if p >= threshold else "recommended"
        print(f"[{label:15s}] P(not recommended)={p:.3f}  (threshold {threshold:.2f})  |  {text}")


if __name__ == "__main__":
    main()

"""Project-wide paths and constants."""
from pathlib import Path

# Project root = the folder that contains `src/`
ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw" / "Womens Clothing E-Commerce Reviews.csv"
DATA_PROCESSED = ROOT / "data" / "processed" / "reviews_clean.csv"
FIG_DIR = ROOT / "figures"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "recommendation_model.joblib"
MODEL_META_PATH = MODEL_DIR / "recommendation_model_meta.json"

KAGGLE_URL = "https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews"

RANDOM_STATE = 42

# Target: the model predicts whether a customer does NOT recommend the product.
# The minority class (about 18%) is the one the business wants to catch, so it is coded as the positive class (1).
TARGET = "not_recommended"

for _d in (FIG_DIR, MODEL_DIR, DATA_PROCESSED.parent):
    _d.mkdir(parents=True, exist_ok=True)

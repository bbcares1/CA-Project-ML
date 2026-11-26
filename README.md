# Will the Customer Recommend It?
### Predicting product recommendation from women's clothing reviews – NUS-ISS Machine Learning Application CA

**Dataset:** [Women's E-Commerce Clothing Reviews (Kaggle)](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) – 23,486 reviews, already included in `data/raw/`.

**Task:** review text (title + body) → **does the customer recommend the product?** (`Recommended IND`).
The minority class *not recommended* (18%) is modelled as the positive class.

## Results at a glance
| | Test set (4,526 reviews) |
|---|---|
| Model | TF-IDF (1–2-grams) + Logistic Regression, tuned threshold 0.27 |
| ROC-AUC / PR-AUC | **0.955 / 0.828** |
| Recall / Precision (not recommended) | **0.86 / 0.70** |
| F1 (not recommended) | **0.770** |
| Majority baseline | F1 0.00, PR-AUC 0.18 |

## Project structure
```
CA_Recommendation_Prediction/
├── notebooks/
│   └── CA_Recommendation_Prediction.ipynb   ← main deliverable (self-contained, executed, with all outputs)
├── src/                                      ← used only by predict.py
│   ├── config.py            model paths
│   └── text_prep.py         same text cleaning as notebook Section 0.1 (needed to load the saved model)
├── data/
│   ├── raw/                 original Kaggle CSV
│   └── processed/           cleaned data with engineered features (written by the notebook)
├── figures/                 every figure in the notebook as PNG (for the technical report)
├── models/                  saved model pipeline + threshold/metrics (written by the notebook)
├── predict.py               command-line scoring of new reviews
├── requirements.txt
└── .vscode/                 interpreter and Jupyter settings
```

## Notebook contents ↔ CA requirements
| Section | CA requirement | Content |
|---|---|---|
| 0 | Setup | Imports, paths, dataset lookup (local / Kaggle / Colab download), helper functions |
| 1 | Part 1 – Data & Feature Engineering | Missing values, duplicates, IQR outliers (log + winsorise), target analysis, **leakage check (Rating excluded)**, binning, one-hot, scaler comparison (Standard vs MinMax vs Robust), PCA |
| 2 | Part 2 – Clustering | K-Means (elbow + silhouette), hierarchical (dendrograms; ward / complete / average / single), DBSCAN (k-distance + grid search), comparison (silhouette, Davies–Bouldin, Calinski–Harabasz), segment profiles vs recommendation rate |
| 3 | Part 3 – Text Vectorization | Preprocessing, **BoW**, **TF-IDF** (1–2-grams), **cosine similarity** (manual check, heatmaps, within/between-class similarity, retrieval), LSA topic clusters |
| 4 | Application | 8 classifiers in 5-fold CV, GridSearchCV, threshold tuning, test evaluation, coefficient interpretation, similarity-based explanation, error analysis, saved pipeline |
| 5 | Conclusions | Summary and limitations |

CA Part 4 (CNN, bonus) uses a different dataset and is in a separate notebook (`../CA Project/CA_Part4_CNN.ipynb`).

## Running on Google Colab or Kaggle
The notebook does not need `src/` or any other project file. Upload only `notebooks/CA_Recommendation_Prediction.ipynb`:
* **Colab:** File → Upload notebook → Runtime → Run all. The dataset is downloaded automatically from Kaggle with `kagglehub` (public dataset, no login). Figures and the model are written to `/content/figures` and `/content/models`.
* **Kaggle:** File → Import Notebook, then **Add Input → Datasets →** *nicapotato/womens-ecommerce-clothing-reviews*, then Run All. The CSV is found under `/kaggle/input/` automatically.

## How to open and run in VS Code
1. **File → Open Folder…** and choose `CA_Recommendation_Prediction`.
2. Install the recommended extensions when VS Code asks (**Python** and **Jupyter**).
3. Open `notebooks/CA_Recommendation_Prediction.ipynb`. The interpreter is preset to Anaconda (`/opt/anaconda3/bin/python`). If VS Code asks, click **Select Kernel → Python Environments → anaconda3**.
4. **Run All**. The full notebook runs in about 1 minute on a laptop.

If packages are missing:
```bash
pip install -r requirements.txt
python -c "import nltk; [nltk.download(p) for p in ['stopwords', 'wordnet', 'omw-1.4']]"
```
(Without the NLTK data, the code falls back to scikit-learn stop words without lemmatisation.)

## Scoring new reviews
After running the notebook once (it saves `models/recommendation_model.joblib`):
```bash
python predict.py "Love it, fits perfectly and so soft!" "Cheap fabric and it runs huge, sending it back."
```
```
[recommended    ] P(not recommended)=0.003  (threshold 0.27)  |  Love it, fits perfectly and so soft!
[NOT recommended] P(not recommended)=0.979  (threshold 0.27)  |  Cheap fabric and it runs huge, sending it back.
```

## Key design decisions
* **`Rating` is excluded from the model (target leakage).** It is almost a duplicate of the label (Rating alone gives ROC-AUC 0.97) and is not available for unlabelled feedback.
* **Negations are kept** in preprocessing and **bigrams** are used, so *"not flattering"* is a negative feature, not a positive one.
* **Clothing terms are kept** even though generic stop-word lists contain them (*top, back, thin, see through, too, up, down…*), so *"sending it back"* and *"too small"* keep their key word. This raised CV PR-AUC from 0.814 to 0.821.
* **Imbalance:** evaluated with PR-AUC / F1 / recall instead of accuracy; the decision threshold is tuned on out-of-fold training predictions, never on the test set.
* **No leakage in evaluation:** all vectorizers and scalers are fitted inside scikit-learn Pipelines on training folds only. The test set is used once, at the end.

# Titanic Survival Predictor

A machine learning project that predicts passenger survival on the Titanic using demographic and ticket data, based on the Kaggle Titanic competition dataset. Trains and compares 2 classification models on the same data.

## Problem Statement

Build a binary classification model that predicts whether a passenger survived (1) or did not survive (0) based on:
- Demographic factors (sex, age)
- Ticket/class factors (passenger class, fare, cabin deck)
- Family factors (siblings/spouses aboard, parents/children aboard)
- Title extracted from name (Mr, Mrs, Miss, Master, Rare)

## Dataset

- **Source:** [Kaggle — Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic/data)
- **Size:** 891 rows, 12 columns
- **Target:** `Survived`
- **Missing values:** `Age` (177 missing), `Cabin` (687 missing), `Embarked` (2 missing)

## Approach

1. **Handle missing values**
   - `Age` — filled with the median age of passengers sharing the same `Pclass` and `Sex`
   - `Embarked` — filled with the most common port (mode)
   - `Cabin` — ~77% missing, too sparse to fill directly. Extracted just the deck letter (first character of the cabin code) into a new `Deck` feature, with missing values marked `"Unknown"`

2. **Feature engineering**
   - `FamilySize` = `SibSp` + `Parch` + 1
   - `IsAlone` — binary flag for passengers traveling without family
   - `Title` — extracted from the `Name` field (Mr, Mrs, Miss, Master), with rare titles (fewer than 10 occurrences) grouped into a single `"Rare"` category

3. **Encode categoricals** — Label-encoded `Sex`, `Embarked`, `Deck`, and `Title`

4. **Train/test split** — 80/20 split, stratified on `Survived`, `random_state=42`

5. **Model training** — Trained 2 classification models on the same split:
   - Logistic Regression
   - Random Forest Classifier (`n_estimators=200`, `max_depth=6`)

6. **Evaluation** — Compared models using accuracy, precision, recall, F1-score, and confusion matrix; inspected feature importance from the Random Forest model

## Results

| Model | Accuracy | Precision (1) | Recall (1) | F1 (1) |
|---|---|---|---|---|
| Logistic Regression | 0.804 | 0.77 | 0.70 | 0.73 |
| Random Forest | 0.821 | 0.78 | 0.74 | 0.76 |

Random Forest slightly outperformed Logistic Regression across every metric, suggesting the relationship between features and survival isn't purely linear — likely driven by interactions such as class and sex combined, which tree-based models capture more naturally.

### Feature Importance (Random Forest)

| Feature | Importance |
|---|---|
| Sex | 0.267 |
| Title | 0.174 |
| Fare | 0.146 |
| Deck | 0.098 |
| Age | 0.097 |
| Pclass | 0.075 |
| FamilySize | 0.055 |
| SibSp | 0.035 |
| Embarked | 0.024 |
| Parch | 0.018 |
| IsAlone | 0.013 |

`Sex` was by far the strongest predictor of survival, followed by `Title` (which itself partly encodes sex and social status) and `Fare` (a proxy for wealth/class).

## Key Takeaway

Simple demographic signals — particularly sex and class/fare — dominated survival prediction, consistent with the historical "women and children first" evacuation priority. The tree-based model's edge over logistic regression suggests some non-linear interaction between these features that a purely linear model can't fully capture.

## Tech Stack

- Python
- pandas, NumPy
- scikit-learn (`LogisticRegression`, `RandomForestClassifier`, `LabelEncoder`, `train_test_split`)

## Project Structure

```
titanic-survival-predictor/
├── data/
│   └── train.csv
├── main.py
└── README.md
```

## How to Run

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install pandas scikit-learn numpy
python main.py
```

## Output

The script prints, for each model:
- Accuracy
- Classification report (precision, recall, F1-score per class)
- Confusion matrix

For the Random Forest model, it additionally prints feature importances, ranked from most to least predictive.
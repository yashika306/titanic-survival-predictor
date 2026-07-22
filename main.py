"""
Titanic Survival Predictor
---------------------------
Binary classification: predict Survived (0/1) from passenger data.
Dataset: Kaggle Titanic competition -> https://www.kaggle.com/competitions/titanic/data
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ---------------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------------
df = pd.read_csv("data/train.csv")

print(df.shape)
print(df.isnull().sum())

# ---------------------------------------------------------------------
# 2. HANDLE MISSING VALUES
# ---------------------------------------------------------------------
# Age: fill missing values with the median age of similar passengers (same Pclass + Sex)
df["Age"] = df.groupby(["Pclass", "Sex"])["Age"].transform(lambda x: x.fillna(x.median()))

# Embarked: only 2 missing — fill with the most common port
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Cabin: ~77% missing — too sparse to fill meaningfully.
# Extract just the deck letter (first character), mark everything else "Unknown"
df["Deck"] = df["Cabin"].str[0].fillna("Unknown")

# ---------------------------------------------------------------------
# 3. FEATURE ENGINEERING
# ---------------------------------------------------------------------
# Family size and whether traveling alone
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

# Title extracted from Name (Mr, Mrs, Miss, Master, Rare)
df["Title"] = df["Name"].str.extract(r",\s*([^\.]*)\.")
rare_titles = df["Title"].value_counts()[df["Title"].value_counts() < 10].index
df["Title"] = df["Title"].replace(rare_titles, "Rare")

# ---------------------------------------------------------------------
# 4. ENCODE CATEGORICALS
# ---------------------------------------------------------------------
# Using LabelEncoder only here (NOT get_dummies as well — pick one approach,
# since get_dummies would delete these columns and rename them, breaking
# the `features` list below).
le = LabelEncoder()
for col in ["Sex", "Embarked", "Deck", "Title"]:
    df[col] = le.fit_transform(df[col])

# ---------------------------------------------------------------------
# 5. SELECT FEATURES
# ---------------------------------------------------------------------
features = [
    "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare",
    "Embarked", "Deck", "FamilySize", "IsAlone", "Title"
]
X = df[features]
y = df["Survived"]

# ---------------------------------------------------------------------
# 6. TRAIN/TEST SPLIT
# ---------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------------------------------------------------
# 7. TRAIN LOGISTIC REGRESSION
# ---------------------------------------------------------------------
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)
log_preds = log_model.predict(X_test)

print("\n=== Logistic Regression ===")
print("Accuracy:", round(accuracy_score(y_test, log_preds), 3))
print(classification_report(y_test, log_preds))
print("Confusion matrix:\n", confusion_matrix(y_test, log_preds))

# ---------------------------------------------------------------------
# 8. TRAIN RANDOM FOREST (for comparison — covered once Part 7/8 works)
# ---------------------------------------------------------------------
rf_model = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)

print("\n=== Random Forest ===")
print("Accuracy:", round(accuracy_score(y_test, rf_preds), 3))
print(classification_report(y_test, rf_preds))
print("Confusion matrix:\n", confusion_matrix(y_test, rf_preds))

# Feature importance — only meaningful for Random Forest, not Logistic Regression
importances = pd.Series(rf_model.feature_importances_, index=features).sort_values(ascending=False)
print("\nFeature importance:\n", importances)
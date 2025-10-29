from __future__ import annotations
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
import os
from collections import Counter

HERE = os.path.dirname(__file__)

def load_data(path: str):
    df = pd.read_csv(path)
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str)
    return df

def train_and_export():
    df = load_data(os.path.join(HERE, "data_seed.csv"))
    # Only base labels; "Thoughtful" comes from time-gap rule
    df = df[df["label"].isin(["Frustration", "Confusion", "Neutral"])].reset_index(drop=True)

    # Check class distribution
    counts = Counter(df["label"])
    n_classes = len(counts)

    # Build pipeline
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_df=0.95)),
        ("clf", LinearSVC())
    ])

    can_stratify = all(c >= 2 for c in counts.values())

    if can_stratify:
        n = len(df)
        # ensure test_size >= n_classes (at least 1 per class)
        test_size = max(int(round(n * 0.2)), n_classes)
        # also ensure we leave at least n_classes for training
        if n - test_size < n_classes:
            test_size = n - n_classes
        # if still too small, fall back to train-on-all
        if test_size < n_classes:
            can_stratify = False

    if can_stratify:
        X_train, X_test, y_train, y_test = train_test_split(
            df["text"], df["label"], test_size=test_size, random_state=42, stratify=df["label"]
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        print(classification_report(y_test, y_pred, digits=4))
    else:
        # Tiny data: fit on all and skip report
        pipe.fit(df["text"], df["label"])
        print("Tiny dataset detected — trained on full data (no holdout split).")

    # Save vectorizer & classifier separately for fast runtime
    vec: TfidfVectorizer = pipe.named_steps["tfidf"]
    clf: LinearSVC = pipe.named_steps["clf"]
    joblib.dump(vec, os.path.join(HERE, "vectorizer.joblib"))
    joblib.dump(clf, os.path.join(HERE, "classifier.joblib"))
    print("Saved vectorizer.joblib and classifier.joblib")

if __name__ == "__main__":
    train_and_export()

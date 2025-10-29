from __future__ import annotations
from typing import Tuple
import joblib
import os

# Time-gap thresholds (seconds)
MEDIUM_MIN = 7
MEDIUM_MAX = 20

# Fallback keyword model if trained model files are missing
def _keyword_baseline(text: str) -> str:
    t = text.lower()
    if any(k in t for k in ["can't", "cannot", "stuck", "this is hard", "frustrat", "angry", "mad"]):
        return "Frustration"
    if any(k in t for k in ["not sure", "idk", "i don't know", "maybe", "how?", "confus", "?"]):
        return "Confusion"
    return "Neutral"

class EmotionModel:
    def __init__(self, model_dir: str):
        vec_path = os.path.join(model_dir, "vectorizer.joblib")
        clf_path = os.path.join(model_dir, "classifier.joblib")
        self.vectorizer = joblib.load(vec_path) if os.path.exists(vec_path) else None
        self.classifier = joblib.load(clf_path) if os.path.exists(clf_path) else None

    def predict_base(self, text: str) -> str:
        """
        Base emotion from text only: 'Frustration' | 'Confusion' | 'Neutral'
        (No 'Thoughtful' here—that's added by time-gap rule)
        """
        if not self.vectorizer or not self.classifier:
            return _keyword_baseline(text)

        X = self.vectorizer.transform([text])
        label = self.classifier.predict(X)[0]
        return label

def map_with_time_gap(base_label: str, time_gap_s: float) -> str:
    """
    Apply pedagogical rule: Medium lag (7–19s) + Neutral -> Thoughtful
    """
    if MEDIUM_MIN <= time_gap_s < MEDIUM_MAX and base_label == "Neutral":
        return "Thoughtful"
    return base_label

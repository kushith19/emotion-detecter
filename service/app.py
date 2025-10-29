from __future__ import annotations
from fastapi import FastAPI
from pydantic import BaseModel, Field
from .emotion_logic import EmotionModel, map_with_time_gap
import os

app = FastAPI(title="Emotion Service", version="1.0")

MODEL_DIR = os.getenv("MODEL_DIR", os.path.join(os.path.dirname(__file__), "..", "model"))
_model = EmotionModel(MODEL_DIR)

class PredictIn(BaseModel):
    answer_text: str = Field(..., min_length=1, description="Student's answer text")
    time_gap_s: float = Field(..., ge=0, description="Seconds between question and answer")

class PredictOut(BaseModel):
    emotion: str

@app.post("/predict", response_model=PredictOut)
def predict(payload: PredictIn):
    base = _model.predict_base(payload.answer_text)
    final_label = map_with_time_gap(base, payload.time_gap_s)
    return PredictOut(emotion=final_label)

@app.get("/health")
def health():
    return {"status": "ok"}

"""SentiTube backend (FastAPI).

Loads the trained BiLSTM model and the cleaned dataset once at startup and
exposes them over HTTP for the Streamlit frontend.
"""
import csv
import json
import os
import threading
from datetime import datetime
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
import tensorflow as tf
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from pydantic import BaseModel, Field

from trainer import FEEDBACK_PATH, clean, run_training

BASE = Path(__file__).resolve().parent.parent
load_dotenv(BASE / ".env")

MODEL_PATH = BASE / "model" / "mrbeast_sentiment_model.keras"
DATA_PATH = BASE / "data" / "mrbeast_final_dataset.csv"
METRICS_PATH = BASE / "model" / "metrics.json"
CLASSES = ["negative", "neutral", "positive"]

state = {}
fb_lock = threading.Lock()
job = {"status": "idle", "message": "No retraining yet."}


@asynccontextmanager
async def lifespan(app: FastAPI):
    for p in (MODEL_PATH, DATA_PATH):
        if not p.exists():
            raise RuntimeError(f"File not found: {p}. See README.md, setup step 2.")
    state["model"] = tf.keras.models.load_model(MODEL_PATH)
    state["data"] = pd.read_csv(DATA_PATH).dropna(subset=["comment", "label"])
    yield
    state.clear()


app = FastAPI(title="SentiTube API", version="1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ---------- helpers ----------
def run_model(texts: list[str]) -> list[dict]:
    probs = state["model"].predict(tf.constant(texts), batch_size=256, verbose=0)
    return [
        {
            "label": CLASSES[int(p.argmax())],
            "confidence": round(float(p.max()), 4),
            "probabilities": {c: round(float(p[i]), 4) for i, c in enumerate(CLASSES)},
        }
        for p in probs
    ]


# ---------- schemas ----------
class TextIn(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


class VideoIn(BaseModel):
    video_id: str = Field(min_length=11, max_length=11)
    max_comments: int = Field(default=300, ge=50, le=2000)


# ---------- routes ----------
@app.get("/health")
def health():
    return {"status": "ok", "rows_in_dataset": len(state["data"])}


@app.post("/predict")
def predict(item: TextIn):
    cleaned = clean(item.text)
    if not cleaned:
        raise HTTPException(400, "Comment has no readable English text.")
    return run_model([cleaned])[0]


@app.get("/data/stats")
def data_stats():
    d = state["data"]
    per_video = (
        d.groupby(["video_title", "label"]).size().unstack(fill_value=0)
        .reindex(columns=CLASSES, fill_value=0)
    )
    per_video["total"] = per_video.sum(axis=1)
    per_video = per_video.sort_values("total", ascending=False).head(10).reset_index()
    return {
        "total": int(len(d)),
        "videos": int(d["video_title"].nunique()),
        "avg_words": round(float(d["comment"].str.split().str.len().mean()), 1),
        "label_counts": {c: int((d["label"] == c).sum()) for c in CLASSES},
        "per_video": per_video.to_dict(orient="records"),
    }


@app.get("/data/sample")
def data_sample(
    label: str = Query("all", pattern="^(all|positive|neutral|negative)$"),
    n: int = Query(20, ge=1, le=200),
):
    d = state["data"]
    if label != "all":
        d = d[d["label"] == label]
    d = d.sample(min(n, len(d)))
    return d[["video_title", "author", "comment", "label"]].to_dict(orient="records")


@app.get("/model/metrics")
def model_metrics():
    if not METRICS_PATH.exists():
        raise HTTPException(404, "metrics.json not found. Run train.py to create it.")
    return json.loads(METRICS_PATH.read_text())


class FeedbackIn(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    label: str = Field(pattern="^(positive|neutral|negative)$")
    predicted: str | None = None


def feedback_df() -> pd.DataFrame:
    if not FEEDBACK_PATH.exists():
        return pd.DataFrame(columns=["comment", "label"])
    return pd.read_csv(FEEDBACK_PATH)


@app.post("/feedback")
def save_feedback(item: FeedbackIn):
    cleaned = clean(item.text)
    if len(cleaned.split()) < 2:
        raise HTTPException(400, "Comment is too short to learn from.")
    with fb_lock:
        is_new = not FEEDBACK_PATH.exists()
        with open(FEEDBACK_PATH, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if is_new:
                w.writerow(["comment", "label", "predicted", "timestamp"])
            w.writerow([cleaned, item.label, item.predicted or "", datetime.now().isoformat(timespec="seconds")])
    return {"saved": True, "total": len(feedback_df())}


@app.get("/feedback/stats")
def feedback_stats():
    fb = feedback_df()
    return {
        "total": int(len(fb)),
        "label_counts": {c: int((fb["label"] == c).sum()) for c in CLASSES} if len(fb) else {},
        "retrain": job,
    }


def _retrain_job():
    try:
        metrics = run_training()
        state["model"] = tf.keras.models.load_model(MODEL_PATH)
        job.update(status="done", message=(
            f"Finished. Test accuracy {metrics['accuracy']:.1%}, macro F1 {metrics['macro_f1']:.2f}, "
            f"{metrics['feedback_rows']} corrections used."))
    except Exception as e:  # keep the old model if anything fails
        job.update(status="error", message=f"Retraining failed: {e}")


@app.post("/retrain")
def retrain():
    if job["status"] == "running":
        raise HTTPException(409, "Training is already running.")
    if len(feedback_df()) == 0:
        raise HTTPException(400, "No corrections saved yet. Correct a few predictions first.")
    job.update(status="running", message="Training started. This takes several minutes; the current model keeps working meanwhile.")
    threading.Thread(target=_retrain_job, daemon=True).start()
    return {"message": job["message"]}


@app.post("/youtube/analyze")
def youtube_analyze(item: VideoIn):
    key = os.environ.get("YOUTUBE_API_KEY")
    if not key:
        raise HTTPException(500, "YOUTUBE_API_KEY is not set. Add it to the .env file.")
    try:
        yt = build("youtube", "v3", developerKey=key, cache_discovery=False)
        meta = yt.videos().list(part="snippet", id=item.video_id).execute()["items"]
        if not meta:
            raise HTTPException(404, "Video not found.")
        title = meta[0]["snippet"]["title"]
        channel = meta[0]["snippet"]["channelTitle"]

        rows, token = [], None
        while len(rows) < item.max_comments:
            res = yt.commentThreads().list(
                part="snippet", videoId=item.video_id, maxResults=100,
                pageToken=token, order="relevance", textFormat="plainText",
            ).execute()
            for it in res["items"]:
                s = it["snippet"]["topLevelComment"]["snippet"]
                rows.append({
                    "author": s["authorDisplayName"],
                    "comment": s["textDisplay"],
                    "likes": s["likeCount"],
                })
            token = res.get("nextPageToken")
            if not token:
                break
    except HttpError as e:
        raise HTTPException(400, f"YouTube API error: {getattr(e, 'reason', e)}")

    rows = rows[: item.max_comments]
    cleaned = [clean(r["comment"]) for r in rows]
    keep = [i for i, c in enumerate(cleaned) if len(c.split()) >= 3]
    preds = run_model([cleaned[i] for i in keep]) if keep else []
    results = [
        {**rows[i], "sentiment": p["label"], "confidence": p["confidence"]}
        for i, p in zip(keep, preds)
    ]
    return {
        "video_id": item.video_id,
        "title": title,
        "channel": channel,
        "fetched": len(rows),
        "analyzed": len(results),
        "results": results,
    }

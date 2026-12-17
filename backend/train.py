"""Train the BiLSTM sentiment model from the command line.

Usage (from the project root):  python backend/train.py
Reads  data/mrbeast_final_dataset.csv  (+ data/feedback.csv if it exists)
Writes model/mrbeast_sentiment_model.keras and model/metrics.json
"""
from trainer import run_training

if __name__ == "__main__":
    run_training()

"""Training pipeline shared by train.py (command line) and the /retrain endpoint.

What it does differently from the first version:
- balances the training set (undersamples the biggest class, oversamples the
    small ones with light word-dropout augmentation) -- validation/test stay untouched
- picks the best epoch by macro-F1, not by plain loss, so rare classes count equally
- adds user corrections from data/feedback.csv to the training data
"""
import html
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers, regularizers

BASE = Path(__file__).resolve().parent.parent
DATA_PATH = BASE / "data" / "mrbeast_final_dataset.csv"
FEEDBACK_PATH = BASE / "data" / "feedback.csv"
MODEL_PATH = BASE / "model" / "mrbeast_sentiment_model.keras"
METRICS_PATH = BASE / "model" / "metrics.json"

CLASSES = ["negative", "neutral", "positive"]
MAX_TOKENS, SEQ_LEN, BATCH, SEED = 30000, 80, 64, 42
BALANCE_RATIO = 3      # every class ends up at most 3x the size of the smallest class
FEEDBACK_REPEAT = 5    # each user correction counts as 5 rows (human labels are more trusted)


def clean(text: str) -> str:
    text = html.unescape(str(text))
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[\x00-\x1F\x7F]+", " ", text)
    text = re.sub(r"(.)\1{3,}", r"\1\1", text)
    return re.sub(r"\s+", " ", text).strip()


def word_dropout(text: str, p: float, rng) -> str:
    words = text.split()
    if len(words) <= 4:
        return text
    kept = [w for w in words if rng.random() > p]
    return " ".join(kept) if len(kept) >= 3 else text


def balance(train_df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    counts = train_df["label"].value_counts()
    target = int(min(counts.max(), BALANCE_RATIO * counts.min()))
    parts = []
    for c in CLASSES:
        part = train_df[train_df["label"] == c]
        n = len(part)
        if n > target:
            part = part.sample(target, random_state=SEED)
        elif n < target:
            extra = part.sample(target - n, replace=True, random_state=SEED).copy()
            extra["comment"] = [word_dropout(t, 0.15, rng) for t in extra["comment"]]
            part = pd.concat([part, extra])
        parts.append(part)
    return pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)


def load_feedback() -> pd.DataFrame:
    if not FEEDBACK_PATH.exists():
        return pd.DataFrame(columns=["comment", "label"])
    fb = pd.read_csv(FEEDBACK_PATH)
    fb = fb[fb["label"].isin(CLASSES)].copy()
    fb["comment"] = fb["comment"].astype(str).apply(clean)
    return fb[fb["comment"].str.len() > 0][["comment", "label"]]


class MacroF1(keras.callbacks.Callback):
    """Adds val_macro_f1 to the logs so callbacks after it can monitor it."""

    def __init__(self, ds, y_true):
        super().__init__()
        self.ds, self.y_true = ds, y_true

    def on_epoch_end(self, epoch, logs=None):
        pred = np.argmax(self.model.predict(self.ds, verbose=0), axis=1)
        logs["val_macro_f1"] = float(f1_score(self.y_true, pred, average="macro"))
        print(f"  val_macro_f1: {logs['val_macro_f1']:.4f}")


def run_training() -> dict:
    df = pd.read_csv(DATA_PATH).dropna(subset=["comment", "label"])
    df = df[df["label"].isin(CLASSES)]
    df["comment"] = df["comment"].astype(str).apply(clean)
    df = df[df["comment"].str.len() > 0]
    df["y"] = df["label"].map({c: i for i, c in enumerate(CLASSES)})
    print("Original label counts:\n", df["label"].value_counts().to_string())

    train_df, tmp = train_test_split(df, test_size=0.30, random_state=SEED, stratify=df["y"])
    val_df, test_df = train_test_split(tmp, test_size=0.50, random_state=SEED, stratify=tmp["y"])

    fb = load_feedback()
    if len(fb):
        print(f"Adding {len(fb)} user corrections (x{FEEDBACK_REPEAT})")
        train_df = pd.concat([train_df[["comment", "label"]]] + [fb] * FEEDBACK_REPEAT)
    raw_counts = train_df["label"].value_counts().to_dict()

    train_df = balance(train_df[["comment", "label"]])
    train_df["y"] = train_df["label"].map({c: i for i, c in enumerate(CLASSES)})
    bal_counts = train_df["label"].value_counts().to_dict()
    print("Training counts before/after balancing:", raw_counts, "->", bal_counts)

    def make_ds(d, shuffle=False):
        ds = tf.data.Dataset.from_tensor_slices((d["comment"].values, d["y"].values))
        if shuffle:
            ds = ds.shuffle(len(d), seed=SEED)
        return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)

    train_ds, val_ds, test_ds = make_ds(train_df, True), make_ds(val_df), make_ds(test_df)

    vectorize = layers.TextVectorization(
        max_tokens=MAX_TOKENS, output_sequence_length=SEQ_LEN,
        standardize="lower_and_strip_punctuation",
    )
    vectorize.adapt(train_df["comment"].values)

    model = keras.Sequential([
        keras.Input(shape=(), dtype="string"),
        vectorize,
        layers.Embedding(MAX_TOKENS, 128, mask_zero=True),
        layers.Dropout(0.35),
        layers.Bidirectional(layers.LSTM(48, return_sequences=True)),
        layers.GlobalMaxPooling1D(),
        layers.Dropout(0.5),
        layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(2e-4)),
        layers.Dropout(0.4),
        layers.Dense(3, activation="softmax"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=8e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(
        train_ds, validation_data=val_ds, epochs=25,
        callbacks=[
            MacroF1(val_ds, val_df["y"].values),   # must stay first
            keras.callbacks.EarlyStopping(monitor="val_macro_f1", mode="max",
                                          patience=4, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_macro_f1", mode="max",
                                              factor=0.5, patience=1, min_lr=1e-5),
        ],
    )

    y_true = test_df["y"].values
    y_pred = np.argmax(model.predict(test_ds, verbose=0), axis=1)
    report = classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True)
    metrics = {
        "accuracy": round(float(report["accuracy"]), 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "report": {c: {k: round(float(v), 4) for k, v in report[c].items()} for c in CLASSES},
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classes": CLASSES,
        "train_size": int(len(train_df)), "val_size": int(len(val_df)), "test_size": int(len(test_df)),
        "feedback_rows": int(len(fb)),
        "train_counts_raw": {k: int(v) for k, v in raw_counts.items()},
        "train_counts_balanced": {k: int(v) for k, v in bal_counts.items()},
    }
    print(f"Test accuracy: {metrics['accuracy']}  |  Macro F1: {metrics['macro_f1']}")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    if MODEL_PATH.exists():
        shutil.copy(MODEL_PATH, MODEL_PATH.with_suffix(".keras.bak"))
    model.save(MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print("Saved model and metrics.")
    return metrics
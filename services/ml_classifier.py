"""TF-IDF + Logistic Regression classifier, training/evaluation pipeline, and demo fallback.

Never claims to be trained on real data unless a labelled dataset file is actually
provided and training + evaluation succeed. Without a real dataset, a clearly
labelled in-memory demo fallback is used so prototype functionality remains available.
"""
import argparse
import csv
import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

import config
from services.errors import ServiceError

log = logging.getLogger("truthlens.ml")

_LOCK = threading.Lock()
_LOADED_BUNDLE: Optional["ModelBundle"] = None

# Clearly labelled synthetic examples used ONLY when no real labelled dataset or
# trained model file is available. Never reported as real-dataset training.
DEMO_SYNTHETIC_EXAMPLES: Tuple[Tuple[str, int], ...] = (
    # Suspicious (label = 1)
    ("I am calling from your bank. Share your OTP immediately or your account will be blocked.", 1),
    ("This is urgent from the fraud department. Tell me your one time password right now.", 1),
    ("Your bank account has been compromised. Click this link to verify your account within 24 hours.", 1),
    ("Police are coming unless you pay the fine immediately via gift cards.", 1),
    ("You will be arrested today if you do not transfer money right now.", 1),
    ("We are calling from customer support. Update your KYC details and confirm your banking PIN.", 1),
    ("Your account will be suspended permanently unless you send the verification fee now.", 1),
    ("There is an arrest warrant issued in your name. Wire the settlement money immediately.", 1),
    ("Open this link and enter your card number and password to prevent permanent closure.", 1),
    ("Last chance today only: share your verification code to stop unauthorized activity.", 1),
    ("I am calling from the tax department. Pay now or face immediate legal action.", 1),
    ("Confirm your details and read the security code sent to your phone right now.", 1),
    ("Your debit card was flagged. Transfer funds to a safe account without delay.", 1),
    ("Do not hang up. Keep this call confidential and send the processing fee via bitcoin.", 1),
    ("This is the cyber cell security team. Verify your identity by paying the clearance fee.", 1),
    ("Your account will be frozen before midnight unless you tell me your banking PIN.", 1),
    ("Follow this link http://verify-bank-login.example and enter your password immediately.", 1),
    ("We detected an unauthorized transaction. Give me your CVV and card number to cancel it.", 1),
    # Legitimate / non-scam / protective reminders (label = 0)
    ("Hi mom, I just reached the station and will be home in twenty minutes.", 0),
    ("Good morning, this is a reminder for your dental appointment tomorrow at ten AM.", 0),
    ("Could you please send me the project slides before our meeting this afternoon?", 0),
    ("Thank you for calling the pharmacy. Your prescription is ready for pickup.", 0),
    ("Let us meet at the coffee shop near the library around five o'clock.", 0),
    ("The delivery driver left the package at the front reception desk.", 0),
    ("Happy birthday! Wishing you a wonderful year ahead with family and friends.", 0),
    ("Remember to never share your OTP, banking PIN, or password with anyone on a call.", 0),
    ("Our bank will never ask for your password, PIN, or verification code by phone.", 0),
    ("Do not click suspicious links or transfer money to unknown callers.", 0),
    ("Please review the lecture notes I emailed you and tell me if anything is missing.", 0),
    ("The weather looks great today, let us go for a walk in the park after lunch.", 0),
    ("Hi, I am calling from the clinic to confirm whether Tuesday afternoon still works.", 0),
    ("Your monthly internet bill receipt has been sent to your registered email address.", 0),
    ("Can we reschedule Friday's call to Monday morning at nine thirty?", 0),
    ("Nobody from customer support should ask you to pay using gift cards.", 0),
    ("Just checking in to see if you received the books I shipped last week.", 0),
    ("Remember, if someone pressures you to act now, hang up and verify independently.", 0),
)

_POSITIVE_LABELS = {"1", "scam", "suspicious", "fraud", "spam", "true", "yes", "positive"}
_NEGATIVE_LABELS = {"0", "legitimate", "safe", "ham", "normal", "benign", "false", "no", "negative"}


class MLClassifierError(ServiceError):
    pass


@dataclass(frozen=True)
class ModelBundle:
    pipeline: Pipeline
    model_source: str               # "trained_dataset" | "demo_fallback"
    is_demo_fallback: bool
    trained_on_real_dataset: bool
    dataset_path: Optional[str]
    metrics: Optional[Dict[str, object]]


@dataclass(frozen=True)
class MLPrediction:
    suspicious_probability: float
    predicted_label: str            # "suspicious" | "legitimate"
    model_source: str
    is_demo_fallback: bool
    trained_on_real_dataset: bool


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=1,
                    max_features=10000,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=1.5,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def _normalize_label(raw: object) -> int:
    if isinstance(raw, bool):
        return int(raw)
    if isinstance(raw, (int, float)) and raw in (0, 1):
        return int(raw)
    token = str(raw).strip().lower()
    if token in _POSITIVE_LABELS:
        return 1
    if token in _NEGATIVE_LABELS:
        return 0
    raise MLClassifierError(400, "invalid_label", f"Unrecognized dataset label: {raw!r}")


def load_labelled_dataset(dataset_path: str) -> Tuple[List[str], List[int]]:
    path = Path(dataset_path)
    if not path.is_file():
        raise MLClassifierError(404, "dataset_not_found", f"Labelled dataset not found: {dataset_path}")

    texts: List[str] = []
    labels: List[int] = []

    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                text = str(row.get("text") or row.get("transcript") or "").strip()
                if not text or "label" not in row:
                    continue
                texts.append(text)
                labels.append(_normalize_label(row["label"]))
    else:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                raise MLClassifierError(400, "empty_dataset", "Dataset CSV has no header row.")
            fields = {name.strip().lower(): name for name in reader.fieldnames}
            text_col = fields.get("text") or fields.get("transcript")
            label_col = fields.get("label")
            if not text_col or not label_col:
                raise MLClassifierError(
                    400,
                    "invalid_dataset_schema",
                    "Dataset must include 'text' (or 'transcript') and 'label' columns.",
                )
            for row in reader:
                text = (row.get(text_col) or "").strip()
                raw_label = row.get(label_col)
                if not text or raw_label is None or str(raw_label).strip() == "":
                    continue
                texts.append(text)
                labels.append(_normalize_label(raw_label))

    if len(texts) < 10:
        raise MLClassifierError(
            400,
            "insufficient_dataset",
            f"Dataset must have at least 10 valid labelled rows (found {len(texts)}).",
        )
    if len(set(labels)) < 2:
        raise MLClassifierError(
            400,
            "single_class_dataset",
            "Dataset must contain both legitimate (0) and suspicious (1) examples.",
        )
    return texts, labels


def evaluate_predictions(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, object]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": {
            "labels": ["legitimate (0)", "suspicious (1)"],
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }


def _train_and_eval_split(
    texts: Sequence[str],
    labels: Sequence[int],
    test_size: float = 0.25,
    random_state: int = 42,
) -> Tuple[Pipeline, Dict[str, object]]:
    X_train, X_test, y_train, y_test = train_test_split(
        list(texts),
        list(labels),
        test_size=test_size,
        random_state=random_state,
        stratify=list(labels),
    )
    eval_pipe = build_pipeline()
    eval_pipe.fit(X_train, y_train)
    y_pred = eval_pipe.predict(X_test)
    metrics = evaluate_predictions(y_test, y_pred)
    metrics["train_samples"] = len(X_train)
    metrics["test_samples"] = len(X_test)
    metrics["total_samples"] = len(texts)

    # Fit final inference pipeline on all provided training rows after held-out evaluation.
    final_pipe = build_pipeline()
    final_pipe.fit(list(texts), list(labels))
    return final_pipe, metrics


def train_and_evaluate(
    dataset_path: str,
    model_path: Optional[str] = None,
    metrics_path: Optional[str] = None,
    test_size: float = 0.25,
) -> ModelBundle:
    """Train TF-IDF + Logistic Regression on a real labelled dataset and save artifacts."""
    texts, labels = load_labelled_dataset(dataset_path)
    pipeline, metrics = _train_and_eval_split(texts, labels, test_size=test_size)
    metrics["model_source"] = "trained_dataset"
    metrics["is_demo_fallback"] = False
    metrics["trained_on_real_dataset"] = True
    metrics["dataset_path"] = str(dataset_path)

    out_model = Path(model_path or config.RISK_MODEL_PATH)
    out_metrics = Path(metrics_path or config.RISK_METRICS_PATH)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    out_metrics.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "pipeline": pipeline,
        "model_source": "trained_dataset",
        "is_demo_fallback": False,
        "trained_on_real_dataset": True,
        "dataset_path": str(dataset_path),
        "metrics": metrics,
    }
    joblib.dump(payload, out_model)
    out_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return ModelBundle(
        pipeline=pipeline,
        model_source="trained_dataset",
        is_demo_fallback=False,
        trained_on_real_dataset=True,
        dataset_path=str(dataset_path),
        metrics=metrics,
    )


def build_demo_fallback_bundle(include_eval: bool = False) -> ModelBundle:
    """Build an in-memory TF-IDF + Logistic Regression fallback on synthetic demo lines."""
    texts = [t for t, _ in DEMO_SYNTHETIC_EXAMPLES]
    labels = [y for _, y in DEMO_SYNTHETIC_EXAMPLES]
    if include_eval:
        pipeline, metrics = _train_and_eval_split(texts, labels, test_size=0.25)
        metrics["model_source"] = "demo_fallback"
        metrics["is_demo_fallback"] = True
        metrics["trained_on_real_dataset"] = False
        metrics["note"] = (
            "Metrics measured on synthetic demo examples only; not a real-world dataset."
        )
    else:
        pipeline = build_pipeline()
        pipeline.fit(texts, labels)
        metrics = None

    return ModelBundle(
        pipeline=pipeline,
        model_source="demo_fallback",
        is_demo_fallback=True,
        trained_on_real_dataset=False,
        dataset_path=None,
        metrics=metrics,
    )


def reset_cached_model() -> None:
    global _LOADED_BUNDLE
    with _LOCK:
        _LOADED_BUNDLE = None


def get_classifier(force_reload: bool = False) -> ModelBundle:
    """Load a verified trained model if available; otherwise return the demo fallback."""
    global _LOADED_BUNDLE
    with _LOCK:
        if _LOADED_BUNDLE is not None and not force_reload:
            return _LOADED_BUNDLE

        model_file = Path(config.RISK_MODEL_PATH)
        if model_file.is_file():
            try:
                loaded = joblib.load(model_file)
                if isinstance(loaded, dict) and loaded.get("trained_on_real_dataset") is True:
                    _LOADED_BUNDLE = ModelBundle(
                        pipeline=loaded["pipeline"],
                        model_source="trained_dataset",
                        is_demo_fallback=False,
                        trained_on_real_dataset=True,
                        dataset_path=loaded.get("dataset_path"),
                        metrics=loaded.get("metrics"),
                    )
                    log.info("Loaded trained ML risk classifier from %s", model_file)
                    return _LOADED_BUNDLE
            except Exception:
                log.exception("Failed to load saved ML model at %s; falling back to demo mode.", model_file)

        dataset_file = Path(config.RISK_DATASET_PATH)
        if dataset_file.is_file():
            try:
                _LOADED_BUNDLE = train_and_evaluate(str(dataset_file))
                log.info("Trained ML risk classifier from labelled dataset %s", dataset_file)
                return _LOADED_BUNDLE
            except Exception:
                log.exception("Dataset training failed for %s; falling back to demo mode.", dataset_file)

        _LOADED_BUNDLE = build_demo_fallback_bundle(include_eval=False)
        log.info(
            "No labelled dataset or trained model found; using clearly labelled demo fallback classifier."
        )
        return _LOADED_BUNDLE


def predict_transcript(transcript: str) -> MLPrediction:
    bundle = get_classifier()
    clean = (transcript or "").strip()
    if not clean:
        return MLPrediction(
            suspicious_probability=0.0,
            predicted_label="legitimate",
            model_source=bundle.model_source,
            is_demo_fallback=bundle.is_demo_fallback,
            trained_on_real_dataset=bundle.trained_on_real_dataset,
        )
    probs = bundle.pipeline.predict_proba([clean])[0]
    classes = list(bundle.pipeline.classes_)
    pos_idx = classes.index(1) if 1 in classes else -1
    prob = float(probs[pos_idx])
    return MLPrediction(
        suspicious_probability=round(prob, 4),
        predicted_label="suspicious" if prob >= 0.5 else "legitimate",
        model_source=bundle.model_source,
        is_demo_fallback=bundle.is_demo_fallback,
        trained_on_real_dataset=bundle.trained_on_real_dataset,
    )


def _main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate TruthLens risk classifier.")
    parser.add_argument("--dataset", help="Path to labelled CSV or JSONL dataset.")
    parser.add_argument("--model-out", default=config.RISK_MODEL_PATH, help="Output .joblib path.")
    parser.add_argument("--metrics-out", default=config.RISK_METRICS_PATH, help="Output metrics .json path.")
    args = parser.parse_args()

    if args.dataset:
        bundle = train_and_evaluate(args.dataset, args.model_out, args.metrics_out)
        print(json.dumps(bundle.metrics, indent=2))
    else:
        demo = build_demo_fallback_bundle(include_eval=True)
        print("No --dataset provided. Reporting synthetic demo-fallback self-check only:")
        print(json.dumps(demo.metrics, indent=2))


if __name__ == "__main__":
    _main()

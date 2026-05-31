from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.fft_features import (
    compute_log_power_spectrum,
    extract_fft_radial_feature,
    load_gray_image,
)
from src.lbp_features import compute_lbp, extract_lbp_feature


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "outputs" / "models" / "svm_fused_linear.joblib"
IMAGE_SIZE = (32, 32)
LABEL_NAMES = {
    0: ("REAL", "真实图像"),
    1: ("FAKE", "AI 生成图像"),
}


def _is_predictor(candidate: Any) -> bool:
    return hasattr(candidate, "predict") and callable(candidate.predict)


def select_model(payload: Any) -> tuple[Any, dict[str, Any]]:
    """
    Select a sklearn-compatible model from a joblib payload.

    The training script saves {"pipeline": Pipeline(...)}. This helper is more
    tolerant so the front end can still run if the saved format changes.
    """
    metadata: dict[str, Any] = {
        "payload_type": type(payload).__name__,
        "payload_keys": None,
        "model_source": "payload",
    }

    if not isinstance(payload, dict):
        if not _is_predictor(payload):
            raise TypeError(f"Loaded object is not a predictor: {type(payload).__name__}")
        return payload, metadata

    metadata["payload_keys"] = list(payload.keys())

    if _is_predictor(payload.get("pipeline")):
        metadata["model_source"] = "pipeline"
        return payload["pipeline"], metadata

    preferred_keys = ("model", "estimator", "classifier", "clf")
    for key in preferred_keys:
        if _is_predictor(payload.get(key)):
            metadata["model_source"] = key
            return payload[key], metadata

    for key, value in payload.items():
        if _is_predictor(value):
            metadata["model_source"] = key
            return value, metadata

    keys = ", ".join(str(key) for key in payload.keys())
    raise KeyError(f"No sklearn-compatible model found in joblib payload. Keys: {keys}")


def load_model(model_path: Path = MODEL_PATH) -> tuple[Any, dict[str, Any]]:
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    payload = joblib.load(model_path)
    model, metadata = select_model(payload)
    metadata["model_path"] = str(model_path)

    if isinstance(payload, dict):
        for key in ("feature", "model", "train_shape", "test_shape", "accuracy", "f1"):
            if key in payload:
                metadata[key] = payload[key]

    metadata["n_features_in"] = getattr(model, "n_features_in_", None)
    metadata["supports_decision_function"] = hasattr(model, "decision_function")
    metadata["supports_predict_proba"] = hasattr(model, "predict_proba")
    return model, metadata


def extract_single_features(image_path: str | Path) -> dict[str, Any]:
    gray = load_gray_image(image_path, image_size=IMAGE_SIZE)
    log_power, _ = compute_log_power_spectrum(gray)
    lbp_image = compute_lbp(gray)

    fft_feature = extract_fft_radial_feature(gray)
    lbp_feature = extract_lbp_feature(gray)
    fused_feature = np.concatenate([fft_feature, lbp_feature]).astype(np.float32)

    return {
        "gray": gray,
        "log_power": log_power,
        "lbp_image": lbp_image,
        "fft_feature": fft_feature,
        "lbp_feature": lbp_feature,
        "fused_feature": fused_feature,
    }


def predict_image(image_path: str | Path, model_path: Path = MODEL_PATH) -> dict[str, Any]:
    model, model_info = load_model(model_path)
    features = extract_single_features(image_path)

    fused_feature = features["fused_feature"].reshape(1, -1)
    expected_features = model_info.get("n_features_in")
    if expected_features is not None and int(expected_features) != fused_feature.shape[1]:
        raise ValueError(
            "Feature dimension mismatch: "
            f"model expects {expected_features}, got {fused_feature.shape[1]}."
        )

    pred = int(model.predict(fused_feature)[0])
    label, label_zh = LABEL_NAMES.get(pred, (str(pred), "未知类别"))

    if hasattr(model, "decision_function"):
        raw_score = np.asarray(model.decision_function(fused_feature)).ravel()
        score = float(raw_score[0])
        score_text = f"{score:.6f}"
    else:
        score = None
        score_text = "当前模型不支持判别分数"

    return {
        "pred": pred,
        "label": label,
        "label_zh": label_zh,
        "score": score,
        "score_text": score_text,
        "model_info": model_info,
        **features,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Predict one image with the fused SVM model.")
    parser.add_argument("image_path", type=Path, help="Path to a jpg/jpeg/png image.")
    args = parser.parse_args()

    result = predict_image(args.image_path)
    print("Prediction:", result["label"], result["label_zh"])
    print("Class id:", result["pred"])
    print("Score:", result["score_text"])
    print("Feature shape:", result["fused_feature"].shape)

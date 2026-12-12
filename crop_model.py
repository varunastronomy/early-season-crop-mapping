"""Reusable features and model bundle for the parcel classification pipeline."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import sklearn

from prepare_breizhcrops import FEATURES

SCHEMA_VERSION = 1
ABSTAIN = "No observation"


def feature_matrix(series):
    """Summarize only the supplied monthly prefix, returning an eligibility mask."""
    mask = np.isfinite(series).all(axis=2)
    eligible = mask.any(axis=1)
    present = mask[eligible]
    if not eligible.any():
        return np.empty((0, len(FEATURES) * 4 + 2), dtype=np.float32), eligible

    values = np.where(present[:, :, None], series[eligible], np.nan)
    time = np.arange(series.shape[1])
    count = present.sum(axis=1)
    centered = (time - (present @ time / count)[:, None]) * present
    variance = np.square(centered).sum(axis=1)
    slopes = (np.nan_to_num(values) * centered[:, :, None]).sum(axis=1)
    slopes /= np.maximum(variance, 1)[:, None]
    last = np.max(np.where(present, time, -1), axis=1)
    matrix = np.column_stack((np.nanmedian(values, axis=1), np.nanmax(values, axis=1),
                              values[np.arange(len(last)), last], slopes, count, last))
    return matrix.astype(np.float32), eligible


def score(model, features, eligible):
    labels = np.full(len(eligible), ABSTAIN, dtype="U64")
    confidence = np.full(len(eligible), np.nan)
    if len(features):
        probabilities = model.predict_proba(features)
        indices = probabilities.argmax(axis=1)
        labels[eligible] = model.classes_[indices]
        confidence[eligible] = probabilities[np.arange(len(indices)), indices]
    return labels, confidence


def save_model(path, model, month, dataset, seed, train_rows, validation_rows):
    bundle = {
        "schema_version": SCHEMA_VERSION,
        "month": month,
        "feature_names": tuple(FEATURES),
        "sklearn_version": sklearn.__version__,
        "training_dataset_sha256": dataset,
        "seed": seed,
        "training_rows": train_rows,
        "validation_rows": validation_rows,
        "model": model,
    }
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        staging = Path(handle.name)
    try:
        joblib.dump(bundle, staging, compress=3)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def load_model(path):
    # joblib is intended here only for locally trained, trusted artifacts.
    bundle = joblib.load(path)
    if (bundle["schema_version"] != SCHEMA_VERSION
            or tuple(bundle["feature_names"]) != tuple(FEATURES)):
        raise ValueError("Model and inference feature schemas differ.")
    return bundle

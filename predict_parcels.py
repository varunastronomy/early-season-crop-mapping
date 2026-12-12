"""Run a saved crop model on new Sentinel-2 parcel observations."""

import argparse
import calendar
from collections import Counter
from datetime import date
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np
import pandas as pd

from crop_model import feature_matrix, load_model, score
from prepare_breizhcrops import BANDS, FEATURES
from prepare_large import OBSERVATION_COLUMNS, monthly_vector


def read_parcels(path):
    collection = json.loads(path.read_text())
    if collection.get("type") != "FeatureCollection" or "crs" in collection:
        raise ValueError("Expected a WGS84 GeoJSON FeatureCollection without a legacy CRS.")
    features = collection.get("features")
    if not features:
        raise ValueError("The parcel collection is empty.")
    ids = []
    for feature in features:
        parcel_id = str((feature.get("properties") or {}).get("parcel_id", "")).strip()
        if not parcel_id or parcel_id == "None":
            raise ValueError("Every parcel needs a nonempty properties.parcel_id.")
        geometry = feature.get("geometry") or {}
        geometry_type = geometry.get("type")
        coordinates = geometry.get("coordinates")
        if geometry_type not in {"Polygon", "MultiPolygon"} or not coordinates:
            raise ValueError(f"Expected a polygon or multipolygon for {parcel_id}.")
        polygons = [coordinates] if geometry_type == "Polygon" else coordinates
        for polygon in polygons:
            if not polygon:
                raise ValueError(f"Empty parcel geometry for {parcel_id}.")
            for ring in polygon:
                if len(ring) < 4 or ring[0] != ring[-1]:
                    raise ValueError(f"Invalid polygon ring for {parcel_id}.")
                for point in ring:
                    if len(point) < 2 or not (-180 <= point[0] <= 180 and -90 <= point[1] <= 90):
                        raise ValueError(f"Geometry is outside WGS84 bounds for {parcel_id}.")
        ids.append(parcel_id)
    if len(ids) != len(set(ids)):
        raise ValueError("Parcel IDs must be unique.")
    return features, ids


def prepare_inputs(observations, ids, cutoff):
    expected = {"parcel_id", *OBSERVATION_COLUMNS}
    if missing := expected - set(observations.columns):
        raise ValueError(f"Missing observation columns: {', '.join(sorted(missing))}")
    dates = pd.to_datetime(observations["doa"], format="%Y-%m-%d", errors="coerce")
    matching = observations.parcel_id.isin(ids)
    dated = dates.notna()
    same_year = dates.dt.year.eq(cutoff.year)
    on_time = dates.le(pd.Timestamp(cutoff))
    input_rows = matching & dated & same_year & on_time
    bands = observations.loc[input_rows, ["QA60", *BANDS]].apply(pd.to_numeric, errors="coerce")
    numeric = np.isfinite(bands.to_numpy()).all(axis=1) & bands.ge(0).all(axis=1).to_numpy()
    clear = bands["QA60"].eq(0).to_numpy()
    good = bands.loc[numeric & clear].assign(
        parcel_id=observations.loc[bands.index[numeric & clear], "parcel_id"],
        date=dates.loc[bands.index[numeric & clear]],
    )
    grouped = {key: group for key, group in good.groupby("parcel_id", sort=False)}
    monthly = np.full((len(ids), 12, len(FEATURES)), np.nan, dtype=np.float32)
    counts = np.zeros((len(ids), 12), dtype=np.int32)
    for i, parcel_id in enumerate(ids):
        if parcel_id in grouped:
            group = grouped[parcel_id]
            monthly[i], counts[i] = monthly_vector(group["date"].to_numpy(dtype="datetime64[D]"),
                                                   group[["QA60", *BANDS]].to_numpy(float), cutoff.year)
    counters = {
        "observation_rows": len(observations),
        "unmatched_parcel_rows": int((~matching).sum()),
        "invalid_date_rows": int((matching & ~dated).sum()),
        "outside_year_rows": int((matching & dated & ~same_year).sum()),
        "after_cutoff_rows": int((matching & same_year & ~on_time).sum()),
        "invalid_band_or_qa_rows": int((~numeric).sum()),
        "cloud_flagged_rows": int((numeric & ~clear).sum()),
        "usable_acquisitions": int(counts.sum()),
    }
    return monthly[:, :cutoff.month], counts[:, :cutoff.month], counters


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        stage = Path(handle.name)
        try:
            json.dump(value, handle, allow_nan=False, separators=(",", ":"))
            handle.write("\n")
        except (TypeError, ValueError, OSError):
            stage.unlink(missing_ok=True)
            raise
    try:
        stage.replace(path)
    finally:
        stage.unlink(missing_ok=True)


def run(model, observations, parcels, cutoff, output, report, threshold):
    started = time.perf_counter()
    bundle = load_model(model)
    if cutoff.month != bundle["month"] or cutoff.day != calendar.monthrange(cutoff.year, cutoff.month)[1]:
        raise ValueError(f"Supply a month-end cutoff in the model's month ({bundle['month']}).")
    features, ids = read_parcels(parcels)
    table = pd.read_csv(observations, dtype={"parcel_id": str})
    sequence, counts, quality = prepare_inputs(table, ids, cutoff)
    matrix, eligible = feature_matrix(sequence)
    labels, confidence = score(bundle["model"], matrix, eligible)
    flags = Counter()
    for i, feature in enumerate(features):
        if not eligible[i]:
            status = "no_usable_observations"
        elif confidence[i] < threshold:
            status = "low_confidence"
        else:
            status = "scored"
        flags[status] += 1
        properties = feature.get("properties") or {}
        feature["properties"] = {**properties, "crop_prediction": str(labels[i]) if eligible[i] else None,
                                 "confidence": float(confidence[i]) if eligible[i] else None,
                                 "status": status, "cutoff_date": cutoff.isoformat(),
                                 "usable_acquisitions": int(counts[i].sum()),
                                 "months_with_usable_data": int((counts[i] > 0).sum())}
    write_json(output, {"type": "FeatureCollection", "features": features})
    summary = {**quality, "cutoff_date": cutoff.isoformat(), "parcels": len(ids),
               "coverage": float(eligible.mean()), "low_confidence_threshold": threshold,
               "status_counts": dict(flags),
               "median_confidence": float(np.nanmedian(confidence)) if eligible.any() else None,
               "training_dataset_sha256": bundle["training_dataset_sha256"],
               "elapsed_seconds": time.perf_counter() - started}
    write_json(report, summary)
    print(f"{len(ids):,} parcels · {summary['coverage']:.1%} coverage · "
          f"{flags['low_confidence']:,} low-confidence · {summary['elapsed_seconds']:.2f} seconds",
          flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--observations", required=True, type=Path)
    parser.add_argument("--parcels", required=True, type=Path)
    parser.add_argument("--cutoff", required=True, type=date.fromisoformat)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--low-confidence", type=float, default=0.6)
    args = parser.parse_args()
    if not 0 <= args.low_confidence <= 1:
        parser.error("Confidence threshold must be between zero and one.")
    report = args.report or args.out.with_suffix(".quality.json")
    targets = {args.out.resolve(), report.resolve()}
    inputs = {path.resolve() for path in (args.model, args.observations, args.parcels)}
    if len(targets) != 2 or targets & inputs:
        parser.error("Use different paths for all inputs and outputs.")
    try:
        run(args.model, args.observations, args.parcels, args.cutoff,
            args.out, report, args.low_confidence)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Batch failed: {error}\n")


if __name__ == "__main__":
    main()

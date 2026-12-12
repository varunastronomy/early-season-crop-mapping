"""Fit and benchmark crop models on geographic and later-year holdouts."""

import argparse
import calendar
import hashlib
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score

from crop_model import ABSTAIN, feature_matrix, load_model, save_model, score

SPLITS = {
    "training": ((2017, "frh01"), (2017, "frh02")),
    "validation": ((2017, "frh03"),),
    "geographic_2017": ((2017, "frh04"),),
    "temporal_2018": ((2018, "frh01"),),
    "spatiotemporal_2018": ((2018, "frh04"),),
}


def select(data, strata):
    where = np.zeros(len(data["year"]), dtype=bool)
    for year, region in strata:
        where |= (data["year"] == year) & (data["region"] == region)
    return where


def training_fingerprint(data, mask):
    fingerprint = hashlib.sha256()
    for name in ("year", "region", "parcel_id", "crop", "indices"):
        selected = data[name][mask]
        if selected.dtype.kind == "U":
            selected = selected.astype("<U64")
        fingerprint.update(np.ascontiguousarray(selected).tobytes())
    return fingerprint.hexdigest()


def train_model(month, X, eligible, truth, classes, splits, trees, jobs, seed):
    train = splits["training"]
    validation = splits["validation"]
    training_truth = truth[train & eligible]
    if len(np.unique(training_truth)) < 2:
        raise ValueError("Training requires at least two represented crops.")

    decisions = []
    winner = None
    best_f1 = -np.inf
    validation_features = X[validation[eligible]]
    validation_eligible = eligible[validation]
    validation_truth = truth[validation]
    validation_classes = classes[np.isin(classes, validation_truth)]
    for leaf_size in (2, 8):
        start = time.perf_counter()
        model = RandomForestClassifier(n_estimators=trees, max_depth=22, min_samples_leaf=leaf_size,
                                       class_weight="balanced_subsample", n_jobs=jobs,
                                       random_state=seed)
        model.fit(X[train[eligible]], training_truth)
        predictions, _ = score(model, validation_features, validation_eligible)
        f1 = f1_score(validation_truth, predictions, labels=validation_classes,
                      average="macro", zero_division=0)
        decisions.append({"cutoff_month": month, "min_samples_leaf": leaf_size,
                          "validation_macro_f1": f1, "fit_and_validate_seconds": time.perf_counter() - start})
        if f1 > best_f1:
            winner, best_f1 = model, f1

    return winner, decisions


def evaluate(month, X, eligible, data, splits, model):
    truth = data["crop"]
    classes = data["classes"]
    labels, counts = np.unique(truth[splits["training"] & eligible], return_counts=True)
    rows, detail, forecasts = [], [], []
    for name, split in splits.items():
        if name == "training":
            continue
        observed = truth[split]
        support = np.count_nonzero(observed[:, None] == classes[None, :], axis=0)
        selected = classes[support > 0]
        mask = eligible[split]
        baseline = np.full(len(observed), ABSTAIN, dtype="U64")
        baseline[mask] = labels[np.argmax(counts)]
        start = time.perf_counter()
        classified, confidence = score(model, X[split[eligible]], mask)
        elapsed = time.perf_counter() - start
        for model_name, predicted in (("Majority", baseline), ("Random forest", classified)):
            per_class = classification_report(observed, predicted, labels=classes.tolist(),
                                              output_dict=True, zero_division=0)
            rows.append({
                "cutoff_month": month, "split": name, "model": model_name,
                "parcels": len(observed), "classes_present": len(selected),
                "coverage": mask.mean(),
                "macro_f1": f1_score(observed, predicted, labels=selected.tolist(),
                                     average="macro", zero_division=0),
                "accuracy": np.mean(observed == predicted),
                "prediction_seconds": elapsed if model_name == "Random forest" else None,
            })
            for crop in classes:
                detail.append({"cutoff_month": month, "split": name, "model": model_name,
                               "crop": crop, **per_class[crop]})
        forecasts.append(pd.DataFrame({
            "parcel_id": data["parcel_id"][split], "year": data["year"][split],
            "region": data["region"][split], "split": name, "cutoff_month": month,
            "observed_crop": observed, "predicted_crop": classified,
            "confidence": confidence, "usable_acquisitions": data["observations"][split, :month].sum(axis=1),
        }))
        print(f"{calendar.month_abbr[month]}  {name:<23}  "
              f"F1 {rows[-1]['macro_f1']:.3f}  coverage {mask.mean():.1%}  n={len(observed):,}",
              flush=True)

    return rows, detail, forecasts


def plot(metrics, output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    labels = {
        "geographic_2017": ("New region · 2017", "#125f55"),
        "temporal_2018": ("Later year · familiar region", "#a34d1c"),
        "spatiotemporal_2018": ("Later year · new region", "#27528d"),
    }
    for split, (name, color) in labels.items():
        rows = metrics[(metrics.split == split) & (metrics.model == "Random forest")]
        axes[0].plot(rows.cutoff_month, rows.macro_f1, "o-", color=color, label=name)
        axes[1].plot(rows.cutoff_month, rows.coverage, "o-", color=color, label=name)
    months = sorted(metrics.cutoff_month.unique())
    for ax, title, ylabel in zip(axes, ("Crop classification", "Usable observations"),
                                 ("Macro-F1", "Share of scored parcels")):
        ax.set(title=title, ylim=(0, 1.025), ylabel=ylabel,
               xlabel="Observations available through month-end")
        ax.set_xticks(months, [calendar.month_abbr[m] for m in months])
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, loc="lower right", fontsize=9)
    fig.suptitle("Early-season crop mapping across region and year", fontweight="bold")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/large/parcels.npz"))
    parser.add_argument("--out", type=Path, default=Path("runs/large"))
    parser.add_argument("--cutoffs", nargs="+", type=int, default=[3, 5, 7, 9, 12])
    parser.add_argument("--trees", type=int, default=80)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fit-only", action="store_true", help="Fit using only training and validation strata.")
    parser.add_argument("--models", type=Path, help="Evaluate previously fitted model bundles.")
    args = parser.parse_args()
    months = sorted(set(args.cutoffs))
    if args.fit_only and args.models:
        parser.error("--fit-only and --models cannot be used together.")
    if any(month not in range(1, 13) for month in months) or min(args.jobs, args.trees) < 1:
        parser.error("Use months 1–12 and positive jobs and tree counts.")
    digest = hashlib.sha256()
    with args.data.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    data_hash = digest.hexdigest()
    with np.load(args.data, allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}

    expected = {name: strata for name, strata in SPLITS.items()
                if not args.fit_only or name in {"training", "validation"}}
    splits = {name: select(data, strata) for name, strata in expected.items()}
    membership = np.sum(list(splits.values()), axis=0)
    if any(not mask.any() for mask in splits.values()) or np.any(membership > 1):
        raise ValueError("The declared splits must be populated and disjoint.")
    if args.fit_only:
        keep = membership == 1
        for name in ("year", "region", "parcel_id", "indices", "observations", "crop"):
            data[name] = data[name][keep]
        splits = {name: mask[keep] for name, mask in splits.items()}
    elif np.any(membership != 1):
        raise ValueError("All records must belong to a declared evaluation split.")
    keys = np.rec.fromarrays([data["year"], data["parcel_id"]])
    if len(np.unique(keys)) != len(keys):
        raise ValueError("Duplicate parcel ID within a year across the benchmark.")
    if not np.isin(data["crop"], data["classes"]).all():
        raise ValueError("Every observed crop must be present in the dataset's class mapping.")

    args.out.mkdir(parents=True, exist_ok=True)
    training_hash = training_fingerprint(data, splits["training"] | splits["validation"])
    rows, per_class, forecasts, choices = [], [], [], []
    for month in months:
        X, eligible = feature_matrix(data["indices"][:, :month])
        filename = f"random_forest_month_{month:02}.joblib"
        if args.models:
            bundle = load_model(args.models / filename)
            if (bundle["training_dataset_sha256"] != training_hash or bundle["month"] != month):
                raise ValueError(f"Model {filename} does not match the current training data and cutoff.")
            model = bundle["model"]
        else:
            model, decisions = train_model(month, X, eligible, data["crop"], data["classes"], splits,
                                           args.trees, args.jobs, args.seed)
            save_model(args.out / filename, model, month, training_hash, args.seed,
                       int(splits["training"].sum()), int(splits["validation"].sum()))
            choices.extend(decisions)
            print(f"{calendar.month_abbr[month]} · model saved", flush=True)
        if not args.fit_only:
            results = evaluate(month, X, eligible, data, splits, model)
            for target, values in zip((rows, per_class, forecasts), results):
                target.extend(values)
    if choices:
        pd.DataFrame(choices).to_csv(args.out / "validation_choices.csv", index=False)
    if args.fit_only:
        return
    metrics = pd.DataFrame(rows)
    metrics.to_csv(args.out / "metrics.csv", index=False)
    pd.DataFrame(per_class).to_csv(args.out / "per_class.csv", index=False)
    pd.concat(forecasts, ignore_index=True).to_csv(args.out / "predictions.csv.gz", index=False)
    plot(metrics, args.out / "season_progress.png")
    run = {
        "splits": SPLITS, "parcel_years": len(keys),
        "split_counts": {name: int(mask.sum()) for name, mask in splits.items()},
        "cutoffs": months, "sample_seed": int(data["sample_seed"]),
        "model_seed": int(model.random_state), "trees": int(model.n_estimators),
        "dataset_sha256": data_hash, "training_data_sha256": training_hash, "scikit_learn": sklearn.__version__,
        "numpy": np.__version__, "pandas": pd.__version__,
    }
    (args.out / "run.json").write_text(json.dumps(run, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Compare crop classifiers at calendar cutoffs on held-out BreizhCrops parcels."""

import argparse
import calendar
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

TRAIN_REGIONS = ("frh01", "frh02")
VALID_REGION = "frh03"
TEST_REGION = "frh04"


def summarize(series):
    """Compute index statistics using only available monthly observations."""
    rows = []
    for parcel in series:
        valid_months = np.flatnonzero(np.isfinite(parcel).all(axis=1))
        values = parcel[valid_months]
        time = valid_months - valid_months.mean()
        slope = time @ values / max(time @ time, 1)
        rows.append(np.r_[np.median(values, axis=0), values.max(axis=0),
                          values[-1], slope, len(valid_months), valid_months[-1]])
    return np.array(rows)


def cnn_input(series):
    mask = np.isfinite(series).all(axis=2, keepdims=True)
    features = np.concatenate([np.where(mask, series, 0), mask], axis=2)
    return torch.from_numpy(features.transpose(0, 2, 1).astype(np.float32))


def train_cnn(series, labels, train, valid, class_count, epochs, seed):
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Conv1d(series.shape[2] + 1, 24, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv1d(24, 24, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(24 * series.shape[1], class_count),
    )
    X = cnn_input(series)
    y = torch.from_numpy(labels)
    loader = DataLoader(TensorDataset(X[train], y[train]), batch_size=64, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    counts = np.bincount(labels[train], minlength=class_count)
    loss = nn.CrossEntropyLoss(weight=torch.from_numpy(1 / np.sqrt(counts.clip(min=1))).float())
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    best_score = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        for batch, target in loader:
            optimizer.zero_grad()
            loss(model(batch), target).backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            predictions = model(X[valid]).argmax(dim=1).numpy()
        score = macro_f1(labels[valid], predictions)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {key: value.clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    with torch.inference_mode():
        return model(X).argmax(dim=1).numpy(), best_epoch


def macro_f1(truth, predictions):
    return float(f1_score(truth, predictions, labels=np.unique(truth),
                          average="macro", zero_division=0))


def evaluate(dataset, cutoffs, epochs, seed):
    series = dataset["indices"]
    classes = dataset["classes"]
    regions = dataset["region"]
    labels = np.searchsorted(classes, dataset["crop"]).astype(np.int64)
    test = regions == TEST_REGION
    test_ids = dataset["parcel_id"][test]
    truth = labels[test]
    supported = np.unique(truth)
    class_names = np.append(classes, "No observation")
    metrics = []
    prediction_tables = []
    reports = {}

    for month in cutoffs:
        prefix = series[:, :month]
        available = np.isfinite(prefix).all(axis=2).any(axis=1)
        train = np.isin(regions, TRAIN_REGIONS) & available
        valid = (regions == VALID_REGION) & available
        eligible_test = available[test]
        if len(supported) == 0 or not valid.any() or len(np.unique(labels[train])) < 2:
            raise ValueError(f"Insufficient training, validation, or test data for month {month}.")
        forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                        class_weight="balanced_subsample", random_state=seed,
                                        n_jobs=2)
        forest.fit(summarize(prefix[train]), labels[train])
        cnn, best_epoch = train_cnn(prefix, labels, train, valid, len(classes), epochs, seed)
        majority = np.bincount(labels[train]).argmax()
        predictions = {
            "Majority": np.full(len(truth), majority),
            "Random forest": np.full(len(truth), len(classes)),
            "1D CNN": cnn[test].copy(),
        }
        if eligible_test.any():
            predictions["Random forest"][eligible_test] = forest.predict(summarize(prefix[test][eligible_test]))
        for name, pred in predictions.items():
            pred[~eligible_test] = len(classes)
            record = {
                "cutoff_month": month,
                "model": name,
                "macro_f1": macro_f1(truth, pred),
                "coverage": float(eligible_test.mean()),
                "test_parcels": len(truth),
                "train_parcels_with_data": int(train.sum()),
                "validation_parcels_with_data": int(valid.sum()),
                "selected_epoch": best_epoch if name == "1D CNN" else None,
            }
            print(f"{calendar.month_abbr[month]}  {name:14}  F1 {record['macro_f1']:.3f}  "
                  f"coverage {record['coverage']:.1%}", flush=True)
            metrics.append(record)
            reports[f"{month:02}/{name}"] = classification_report(
                truth, pred, labels=supported, target_names=classes[supported], output_dict=True,
                zero_division=0)
            prediction_tables.append(pd.DataFrame({
                "region": TEST_REGION, "parcel_id": test_ids, "cutoff_month": month,
                "model": name, "observed_crop": classes[truth], "predicted_crop": class_names[pred],
            }))
    return pd.DataFrame(metrics), pd.concat(prediction_tables, ignore_index=True), reports


def plot_scores(metrics, output):
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    colors = {"Majority": "#7c8794", "Random forest": "#14685e", "1D CNN": "#bd511e"}
    for name, group in metrics.groupby("model", sort=False):
        ax.plot(group.cutoff_month, group.macro_f1, "o-", label=name,
                color=colors[name], linewidth=2)
    cutoffs = sorted(metrics.cutoff_month.unique())
    ax.set(ylim=(0, 1), xlabel="Observations available through month-end",
           ylabel="Macro-F1", title="How early can Sentinel-2 identify a crop?")
    ax.set_xticks(cutoffs, [calendar.month_abbr[month] for month in cutoffs])
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="Held-out region · FRH04", frameon=False, loc="upper left")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/parcels.npz"))
    parser.add_argument("--out", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--cutoffs", nargs="+", type=int, default=[3, 5, 7, 9, 12])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    cutoffs = sorted(set(args.cutoffs))
    if any(month not in range(1, 13) for month in cutoffs) or args.epochs < 1:
        parser.error("Use cutoff months 1–12 and at least one epoch.")
    torch.set_num_threads(2)
    with np.load(args.data, allow_pickle=False) as dataset:
        metrics, predictions, reports = evaluate(dataset, cutoffs, args.epochs, args.seed)
        sample_seed = int(dataset["sample_seed"])
        parcels_per_region = int(dataset["parcels_per_region"])
    args.out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.out / "metrics.csv", index=False)
    predictions.to_csv(args.out / "predictions.csv", index=False)
    (args.out / "per_class.json").write_text(json.dumps(reports, indent=2) + "\n")
    configuration = {
        "dataset": "BreizhCrops Sentinel-2 L1C 2017",
        "train_regions": TRAIN_REGIONS, "validation_region": VALID_REGION, "test_region": TEST_REGION,
        "cutoffs": cutoffs, "epochs": args.epochs, "model_seed": args.seed,
        "sample_seed": sample_seed, "parcels_per_region": parcels_per_region,
        "versions": {"numpy": np.__version__, "torch": str(torch.__version__)},
    }
    (args.out / "run.json").write_text(json.dumps(configuration, indent=2) + "\n")
    plot_scores(metrics, args.out / "season_progress.png")


if __name__ == "__main__":
    main()

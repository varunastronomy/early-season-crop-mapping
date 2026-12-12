"""Prepare parcel time series from the official BreizhCrops ZIP archives."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import fsspec
import numpy as np
import pandas as pd

SOURCE = "https://breizhcrops.s3.eu-central-1.amazonaws.com"
REGIONS = ("frh01", "frh02", "frh03", "frh04")
BANDS = ("B4", "B5", "B8", "B8A", "B11")
COLUMNS = ["doa", "QA60", *BANDS]
FEATURES = ("NDVI", "NDRE", "NDMI")


def normalized_difference(left, right):
    denominator = left + right
    return ((left - right) / denominator.where(denominator > 0)).clip(-1, 1)


def monthly_features(observations):
    """Aggregate valid observations into 12 calendar bins without interpolation."""
    dates = pd.to_datetime(observations["doa"], errors="coerce")
    valid = dates.dt.year.eq(2017) & observations["QA60"].eq(0)
    bands = observations.loc[valid, list(BANDS)]
    bands = bands.where(np.isfinite(bands) & (bands >= 0))
    indices = pd.DataFrame({
        "NDVI": normalized_difference(bands.B8, bands.B4),
        "NDRE": normalized_difference(bands.B8A, bands.B5),
        "NDMI": normalized_difference(bands.B8, bands.B11),
    }).dropna()
    # A date with more than one tile contributes one daily median.
    daily = indices.groupby(dates.dt.normalize()).median()
    if daily.empty:
        return np.full((12, len(FEATURES)), np.nan, dtype=np.float32)
    monthly = daily.groupby(daily.index.month).median().reindex(range(1, 13))
    return monthly.to_numpy(dtype=np.float32)


def prepare_region(region, mapping, limit, seed, archive_dir):
    base = f"{SOURCE}/2017/L1C/{region}"
    index_source = f"{base}.csv"
    zip_source = f"{base}.zip"
    if archive_dir is not None:
        index_source = archive_dir / f"{region}.csv"
        zip_source = str(archive_dir / f"{region}.zip")

    index = pd.read_csv(index_source, usecols=["id", "CODE_CULTU"],
                        dtype={"id": str, "CODE_CULTU": str})
    index["crop"] = index["CODE_CULTU"].map(mapping)
    index = index.dropna(subset=["crop"]).sort_values("id").drop_duplicates("id")
    if limit and len(index) > limit:
        index = index.sample(n=limit, random_state=seed)
    index = index.set_index("id")
    if index.empty:
        raise ValueError(f"No eligible parcels in {region}.")

    parcel_ids = []
    features = []
    with fsspec.open(zip_source, "rb", block_size=64 * 1024,
                     cache_type="readahead") as source, ZipFile(source) as archive:
        entries = {Path(info.filename).stem: info for info in archive.infolist()
                   if Path(info.filename).suffix.lower() == ".csv"}
        missing = index.index.difference(entries)
        if len(missing):
            raise ValueError(f"{region} index lists {len(missing)} missing archive entries.")
        for parcel_id in sorted(index.index, key=lambda key: entries[key].header_offset):
            with archive.open(entries[parcel_id]) as parcel_file:
                observations = pd.read_csv(parcel_file, usecols=COLUMNS)
            parcel_ids.append(parcel_id)
            features.append(monthly_features(observations))

    print(f"{region.upper()} · {len(parcel_ids):,} parcels", flush=True)
    return np.stack(features), np.array(parcel_ids), index.loc[parcel_ids, "crop"].to_numpy(str)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parcels-per-region", type=int, default=250,
                        help="Seeded random sample from each region; use 0 for all parcels.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--archive-dir", type=Path,
                        help="Use local classmapping.csv and regional CSV/ZIP files.")
    parser.add_argument("--out", type=Path, default=Path("data/parcels.npz"))
    args = parser.parse_args()
    if args.parcels_per_region < 0:
        parser.error("--parcels-per-region must be nonnegative.")
    if args.parcels_per_region == 0 and args.archive_dir is None:
        parser.error("Use local archives for a full benchmark run.")

    mapping_source = (args.archive_dir / "classmapping.csv" if args.archive_dir
                      else f"{SOURCE}/classmapping.csv")
    mapping = pd.read_csv(mapping_source, dtype={"code": str}).set_index("code")["classname"]
    with ThreadPoolExecutor(max_workers=len(REGIONS)) as pool:
        jobs = [pool.submit(prepare_region, region, mapping, args.parcels_per_region,
                            args.seed, args.archive_dir) for region in REGIONS]
        results = [job.result() for job in jobs]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        indices=np.concatenate([result[0] for result in results]),
        parcel_id=np.concatenate([result[1] for result in results]),
        crop=np.concatenate([result[2] for result in results]),
        region=np.repeat(REGIONS, [len(result[0]) for result in results]),
        classes=np.array(sorted(mapping.unique().tolist()), dtype="U"),
        feature_names=np.array(FEATURES),
        sample_seed=args.seed,
        parcels_per_region=args.parcels_per_region,
    )
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

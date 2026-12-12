"""Build a reproducible regional sample from the BreizhCrops yearly archives."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import io
import json
from pathlib import Path
import struct
import time
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile
import zlib

import fsspec
import numpy as np
import pandas as pd
import requests

from prepare_breizhcrops import BANDS, FEATURES, SOURCE

STRATA = ((2017, "frh01"), (2017, "frh02"), (2017, "frh03"), (2017, "frh04"),
          (2018, "frh01"), (2018, "frh04"))
BLOCK_BYTES = 1024 * 1024
LOCAL_HEADER = struct.Struct("<4s5H3I2H")
OBSERVATION_COLUMNS = ("doa", "QA60", *BANDS)


def monthly_vector(dates, values, year):
    """Reduce an observation series into 12 month bins using only valid days."""
    months = dates.astype("datetime64[M]").astype(int) - (year - 1970) * 12
    valid = (months >= 0) & (months < 12) & (values[:, 0] == 0)
    valid &= np.isfinite(values[:, 1:]).all(axis=1) & (values[:, 1:] >= 0).all(axis=1)
    months, dates = months[valid], dates[valid]
    red, edge, nir, narrow_nir, swir = values[valid, 1:].T
    left = np.stack([nir, narrow_nir, nir], axis=1)
    right = np.stack([red, edge, swir], axis=1)
    valid = ((left + right) > 0).all(axis=1)
    indices = (left[valid] - right[valid]) / (left[valid] + right[valid])
    months, dates = months[valid], dates[valid]
    monthly = np.full((12, len(FEATURES)), np.nan, dtype=np.float32)
    counts = np.bincount(months, minlength=12).astype(np.int32)
    if len(indices) == 0:
        return monthly, counts
    order = np.argsort(dates, kind="stable")
    indices, dates = indices[order], dates[order]
    days, starts, repeats = np.unique(dates, return_index=True, return_counts=True)
    daily = indices[starts].copy()
    for i in np.flatnonzero(repeats > 1):
        daily[i] = np.median(indices[starts[i]: starts[i] + repeats[i]], axis=0)
    day_months = days.astype("datetime64[M]").astype(int) - (year - 1970) * 12
    for month in np.unique(day_months):
        monthly[month] = np.median(daily[day_months == month], axis=0)
    return monthly, counts


def parse_member(data, year):
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig")))
    header = next(reader)
    columns = [header.index(column) for column in OBSERVATION_COLUMNS]
    dates = []
    values = []
    for row in reader:
        try:
            date = row[columns[0]][:10]
            if len(date) != 10 or date[:4] != str(year):
                continue
            measurement = [float(row[i]) for i in columns[1:]]
        except (IndexError, ValueError):
            continue
        dates.append(date)
        values.append(measurement)
    return monthly_vector(np.asarray(dates, dtype="datetime64[D]"),
                          np.asarray(values, dtype=float).reshape(-1, len(BANDS) + 1), year)


def get_range(session, url, start, end):
    for attempt in range(4):
        try:
            with session.get(url, headers={"Range": f"bytes={start}-{end - 1}"},
                             timeout=(8, 35)) as response:
                if response.status_code != 206:
                    raise ValueError(f"Expected HTTP 206 for byte range, got {response.status_code}.")
                expected = f"bytes {start}-{end - 1}/"
                if not response.headers.get("Content-Range", "").startswith(expected):
                    raise ValueError("Unexpected content range.")
                payload = response.content
            if len(payload) != end - start:
                raise ValueError("Incomplete byte range.")
            return payload
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def inflate_member(payload, block_start, info):
    offset = info.header_offset - block_start
    signature, *_, name_len, extra_len = LOCAL_HEADER.unpack_from(payload, offset)
    if signature != b"PK\x03\x04":
        raise ValueError(f"Bad ZIP header for {info.filename}")
    offset += LOCAL_HEADER.size + name_len + extra_len
    compressed = payload[offset:offset + info.compress_size]
    if info.compress_type == ZIP_DEFLATED:
        decoded = zlib.decompress(compressed, -zlib.MAX_WBITS)
    elif info.compress_type == ZIP_STORED:
        decoded = compressed
    else:
        raise ValueError(f"Unsupported ZIP compression for {info.filename}")
    if len(decoded) != info.file_size or zlib.crc32(decoded) != info.CRC:
        raise ValueError(f"ZIP integrity check failed for {info.filename}")
    return decoded


def make_stratum(year, region, count, seed, mapping, output):
    path = output / f"{year}-{region}-n{count}-s{seed}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as cache:
            if len(cache["indices"]) != count:
                raise ValueError(f"Incomplete cached stratum {path}")
        print(f"Reusing {path.name}", flush=True)
        return path
    base = f"{SOURCE}/{year}/L1C/{region}"
    index = pd.read_csv(f"{base}.csv", usecols=["id", "CODE_CULTU"],
                        dtype={"id": str, "CODE_CULTU": str})
    index["crop"] = index["CODE_CULTU"].map(mapping)
    eligible = index.dropna(subset=["crop"]).drop_duplicates("id").set_index("id")["crop"].to_dict()
    url = f"{base}.zip"
    groups = {}
    with fsspec.open(url, "rb", block_size=1 << 20, cache_type="none") as remote, ZipFile(remote) as archive:
        for info in archive.infolist():
            filename = Path(info.filename)
            if filename.suffix.lower() == ".csv" and filename.stem in eligible:
                groups.setdefault(info.header_offset // BLOCK_BYTES, []).append(info)
        boundary = archive.start_dir

    rng = np.random.default_rng(np.random.SeedSequence([seed, year, int(region[-1])]))
    arrays, counts, ids, crops = [], [], [], []
    sampled_blocks = 0
    input_bytes = 0
    seen = set()
    with requests.Session() as session:
        for block in rng.permutation(sorted(groups)):
            files = [info for info in groups[block] if Path(info.filename).stem not in seen]
            if not files:
                continue
            if len(files) > count - len(arrays):
                files = [files[i] for i in rng.choice(len(files), count - len(arrays), replace=False)]
            start = min(info.header_offset for info in files)
            end = min(boundary, max(info.header_offset + info.compress_size + 131102 for info in files))
            payload = get_range(session, url, start, end)
            sampled_blocks += 1
            input_bytes += len(payload)
            for info in files:
                parcel_id = Path(info.filename).stem
                if parcel_id in seen:
                    continue
                series, obs_count = parse_member(inflate_member(payload, start, info), year)
                ids.append(parcel_id)
                crops.append(eligible[parcel_id])
                arrays.append(series)
                counts.append(obs_count)
                seen.add(parcel_id)
            if len(arrays) % 5000 < len(files) or len(arrays) == count:
                print(f"{year} {region.upper()} · {len(arrays):,} / {count:,}", flush=True)
            if len(arrays) == count:
                break
    if len(arrays) != count:
        raise ValueError(f"{year} {region} has only {len(arrays)} eligible archived parcels")
    temporary = path.with_suffix(".partial.npz")
    np.savez_compressed(temporary, indices=np.stack(arrays), observations=np.stack(counts),
                        parcel_id=np.array(ids, dtype="U"), crop=np.array(crops, dtype="U"),
                        year=np.repeat(year, len(ids)), region=np.repeat(region, len(ids)),
                        sampled_blocks=sampled_blocks, range_bytes=input_bytes)
    temporary.replace(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-stratum", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("data/large"))
    args = parser.parse_args()
    if min(args.per_stratum, args.workers) < 1 or args.seed < 0:
        parser.error("Require positive counts and a nonnegative seed.")
    args.out.mkdir(parents=True, exist_ok=True)
    mapping = pd.read_csv(f"{SOURCE}/classmapping.csv", dtype={"code": str})
    mapping = mapping.set_index("code")["classname"].to_dict()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(make_stratum, year, region, args.per_stratum,
                               args.seed, mapping, args.out) for year, region in STRATA]
        paths = [future.result() for future in futures]
    columns = ("indices", "observations", "parcel_id", "crop", "year", "region")
    parts = {column: [] for column in columns}
    manifest = {"source": SOURCE, "sample_seed": args.seed, "strata": []}
    for (year, region), path in zip(STRATA, paths):
        with np.load(path, allow_pickle=False) as arrays:
            for column in columns:
                parts[column].append(arrays[column])
            labels, counts = np.unique(arrays["crop"], return_counts=True)
            manifest["strata"].append({
                "year": year, "region": region, "parcels": len(arrays["crop"]),
                "valid_acquisitions": int(arrays["observations"].sum()),
                "sampled_zip_blocks": int(arrays["sampled_blocks"]),
                "downloaded_zip_range_bytes": int(arrays["range_bytes"]),
                "class_counts": dict(zip(labels.tolist(), counts.tolist())),
            })
    combined = {column: np.concatenate(values) for column, values in parts.items()}
    destination = args.out / "parcels.npz"
    temporary = destination.with_suffix(".partial.npz")
    np.savez_compressed(temporary, **combined, classes=np.array(sorted(set(mapping.values())), dtype="U"),
                        feature_names=np.array(FEATURES), sample_seed=args.seed)
    temporary.replace(destination)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved {len(combined['crop']):,} parcel-years to {destination}")


if __name__ == "__main__":
    main()

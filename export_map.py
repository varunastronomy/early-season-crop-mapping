"""Export one cutoff's FRH04 predictions as WGS84 parcel GeoJSON."""

import argparse
import json
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory

import pandas as pd
from pyproj import CRS, Transformer
import shapefile


def export(predictions, shapes, output, month, model):
    table = pd.read_csv(predictions, dtype={"parcel_id": str})
    selected = table[(table.cutoff_month == month) & (table.model == model)]
    if selected.empty or not selected.region.eq("frh04").all():
        raise ValueError("Select a model and cutoff with FRH04 predictions.")
    parcels = selected.set_index("parcel_id").to_dict("index")

    features = []
    with TemporaryDirectory() as directory, tarfile.open(shapes, "r:gz") as archive:
        root = Path(directory)
        # Copy only the four expected regular files into the temporary directory.
        required = {"frh04.shp", "frh04.shx", "frh04.dbf", "frh04.prj"}
        for member in archive:
            filename = Path(member.name).name.lower()
            if member.isfile() and filename in required:
                with archive.extractfile(member) as source, (root / filename).open("wb") as dest:
                    shutil.copyfileobj(source, dest)
                required.remove(filename)
                if not required:
                    break
        if required:
            raise ValueError(f"Missing parcel shapefile components: {sorted(required)}")

        crs = CRS.from_wkt((root / "frh04.prj").read_text().strip())
        transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        with shapefile.Reader(str(root / "frh04.shp")) as reader:
            fields = {field[0] for field in reader.fields}
            id_field = "ID" if "ID" in fields else "ID_PARCEL"
            for record in reader.iterRecords(fields=[id_field]):
                parcel_id = str(record[id_field])
                if parcel_id not in parcels:
                    continue
                geometry = reader.shape(record.oid).__geo_interface__
                polygons = geometry["coordinates"]
                if geometry["type"] == "Polygon":
                    polygons = [polygons]
                elif geometry["type"] != "MultiPolygon":
                    raise ValueError(f"Unexpected geometry for parcel {parcel_id}: {geometry['type']}")
                mapped = [
                    [[transformer.transform(x, y) for x, y, *_ in ring] for ring in polygon]
                    for polygon in polygons
                ]
                if geometry["type"] == "Polygon":
                    mapped = mapped[0]
                features.append({
                    "type": "Feature",
                    "geometry": {"type": geometry["type"], "coordinates": mapped},
                    "properties": {"parcel_id": parcel_id, **parcels.pop(parcel_id)},
                })
    if parcels:
        raise ValueError(f"No geometry matched {len(parcels)} prediction IDs.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"type": "FeatureCollection", "features": features},
                                 allow_nan=False, separators=(",", ":")) + "\n")
    print(f"Exported {len(features):,} parcels to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path("runs/pilot/predictions.csv"))
    parser.add_argument("--shapes", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/pilot/parcels.geojson"))
    parser.add_argument("--month", type=int, default=7)
    parser.add_argument("--model", choices=["Majority", "Random forest", "1D CNN"], default="1D CNN")
    args = parser.parse_args()
    export(args.predictions, args.shapes, args.out, args.month, args.model)


if __name__ == "__main__":
    main()

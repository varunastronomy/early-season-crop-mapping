from datetime import date
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from crop_model import feature_matrix, save_model
from predict_parcels import prepare_inputs, read_parcels, run

HEADER = ["parcel_id", "doa", "QA60", "B4", "B5", "B8", "B8A", "B11"]


class BatchTests(unittest.TestCase):
    def test_cloud_and_future_values_cannot_change_may_features(self):
        original = pd.DataFrame([["A", "2018-05-04", 0, 500, 600, 2000, 1900, 900]],
                                columns=HEADER)
        extra = pd.DataFrame([
            ["A", "2018-06-10", 0, 300, 300, 9000, 8500, 8000],
            ["A", "2018-05-20", 1024, 300, 350, 8000, 7600, 6000],
            ["A", "2017-05-04", 0, 500, 600, 100, 100, 900],
            ["A", "bad-date", 0, 500, 600, 100, 100, 900],
            ["other", "2018-05-04", 0, 500, 600, 100, 100, 900],
        ], columns=HEADER)
        series, counts, quality = prepare_inputs(pd.concat([original, extra], ignore_index=True),
                                                ["A", "B"], date(2018, 5, 31))
        expected, _, _ = prepare_inputs(original, ["A", "B"], date(2018, 5, 31))
        np.testing.assert_allclose(series, expected, equal_nan=True)
        self.assertEqual(counts.sum(), 1)
        self.assertEqual(quality["after_cutoff_rows"], 1)
        self.assertEqual(quality["cloud_flagged_rows"], 1)
        self.assertEqual(quality["outside_year_rows"], 1)
        self.assertEqual(quality["invalid_date_rows"], 1)
        self.assertEqual(quality["unmatched_parcel_rows"], 1)

    def test_model_bundle_writes_predictions_and_abstains_without_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            obs = root / "observations.csv"
            parcels = root / "parcels.geojson"
            model_path = root / "model.joblib"
            output, report = root / "output.geojson", root / "quality.json"
            rows = [["A", "2018-05-04", 0, 500, 600, 2000, 1900, 900],
                    ["C", "2018-05-04", 0, 1500, 1600, 1800, 1600, 1500]]
            data = pd.DataFrame(rows, columns=HEADER)
            data.to_csv(obs, index=False)
            sequence, _, _ = prepare_inputs(data, ["A", "C"], date(2018, 5, 31))
            features, mask = feature_matrix(sequence)
            self.assertTrue(mask.all())
            model = RandomForestClassifier(n_estimators=10, random_state=42)
            model.fit(features, ["barley", "wheat"])
            save_model(model_path, model, 5, "test", 42, 2, 0)
            ring = [[-3, 48], [-2.999, 48], [-2.999, 48.001], [-3, 48]]
            geometry = {"type": "Polygon", "coordinates": [ring]}
            objects = [{"type": "Feature", "properties": {"parcel_id": key}, "geometry": geometry}
                       for key in ["A", "B"]]
            parcels.write_text(json.dumps({"type": "FeatureCollection", "features": objects}))
            result = run(model_path, obs, parcels, date(2018, 5, 31), output, report, 1)
            predictions = json.loads(output.read_text())["features"]
            self.assertEqual(result["coverage"], 0.5)
            self.assertEqual(result["unmatched_parcel_rows"], 1)
            self.assertIsNotNone(predictions[0]["properties"]["crop_prediction"])
            self.assertEqual(predictions[0]["properties"]["status"], "low_confidence")
            self.assertIsNone(predictions[1]["properties"]["confidence"])
            self.assertIsNone(predictions[1]["properties"]["crop_prediction"])
            self.assertEqual(predictions[1]["properties"]["status"], "no_usable_observations")
            self.assertEqual(read_parcels(output)[1], ["A", "B"])
            self.assertEqual(json.loads(report.read_text())["parcels"], 2)
            with self.assertRaisesRegex(ValueError, "month-end"):
                run(model_path, obs, parcels, date(2018, 5, 30), output, report, 0.6)

    def test_missing_columns_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing observation columns"):
            prepare_inputs(pd.DataFrame({"parcel_id": ["A"]}), ["A"], date(2018, 5, 31))


if __name__ == "__main__":
    unittest.main()

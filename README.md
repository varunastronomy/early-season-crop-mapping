<p align="center">
  <img src="assets/crop-mapping-cover.webp" width="100%" alt="Concept illustration showing Earth observation imagery from several dates becoming a crop parcel map">
  <br><sub>AI-generated cover illustration. <a href="#satellite-views-of-the-2018-holdout">View the real Sentinel-2 maps</a>.</sub>
</p>

# Early-season crop mapping from Sentinel-2

How early can satellite observations identify the crop growing in a field? This project measures classification and coverage at five calendar cutoffs, then applies a saved model to new parcel observations and exports a prediction map with batch quality metrics.

## Large benchmark

The large run used **120,000 real parcel-years** and **4,628,758 usable Sentinel-2 acquisitions** across six region-year groups. Each holdout contains 20,000 parcel time series.

| Holdout | May macro-F1 | July macro-F1 | May coverage | Crop types represented |
| --- | ---: | ---: | ---: | ---: |
| New region, 2017 | 0.495 | 0.476 | 99.99% | 8 |
| Familiar region, 2018 | 0.434 | 0.437 | 100.00% | 9 |
| New region, 2018 | 0.437 | 0.436 | 100.00% | 9 |

May and July had the highest held-out scores for these independently fitted Random Forest models.

On the joint holdout, May barley F1 was 0.327 across 802 fields. Sunflower did not occur in the training sample and remains unsupported. Nuts had only 2 training records. Use the per-crop report when assessing rare classes.

![Macro-F1 and observation coverage for the three holdouts](example/large/season_progress.png)

[Metrics](example/large/metrics.csv) · [Per-crop results](example/large/per_class.csv) · [Dataset manifest](example/large/dataset_manifest.json) · [Run configuration](example/large/run.json)

A separate batch command scored **250 real 2018 fields** from their raw parcel-level observations and polygons. The saved model reproduced their May benchmark predictions, confidence scores, and usable acquisition counts. The quality report logged 18,997 post-cutoff rows, which were ignored, and 131 parcels flagged as low confidence. [Batch quality report](example/large/batch_quality.json)

| Split | Parcel time series |
| --- | --- |
| Training | 2017 FRH01 and FRH02 |
| Model selection | 2017 FRH03 |
| Geographic holdout | 2017 FRH04 |
| Later-year holdout in familiar geography | 2018 FRH01 |
| Later-year holdout in new geography | 2018 FRH04 |

The benchmark retrains the Random Forest at each cutoff and selects the leaf-size setting using 2017 FRH03. The test sets are scored after selection. The later-year test in FRH01 uses a familiar region, where the same physical fields can occur in both years. The 2018 FRH04 test assesses the combined shift to a later year and a new region.

The sample uses seeded groups of neighbouring members in each official ZIP archive to limit download size. The manifest records label counts and usable acquisitions for each region-year. The labels come from the BreizhCrops parcel dataset in Brittany, France. Generalization to Indian farms remains untested.

## Satellite views of the 2018 holdout

The three panels show May 2018 Sentinel-2 true colour, the May model's parcel classifications, and the recorded crop labels. Parcel boundaries come from the French agricultural register. The model classifies existing parcels from a satellite time series through 31 May. The single satellite frame provides visual context.

![Sentinel-2 view and crop classifications for 44 test fields in Brittany](example/large/imagery/may-2018-satellite-view-2.png)

[Site 1 · riverside fields](example/large/imagery/may-2018-satellite-view-1.png) · [Site 2 · mixed farmland](example/large/imagery/may-2018-satellite-view-2.png) · [Scene metadata](example/large/imagery/scenes.json)

At Site 1 the model matched 19 of 54 recorded labels and flagged 52 fields below a score of 0.60. At Site 2 it matched 33 of 44 and flagged 24. The windows were selected for high test-parcel density and geographic separation.

Across all 20,000 fields in the 2018 geographic holdout, the May model was correct on **65.9%**. Using the existing 0.60 score threshold kept **9,061 fields (45.3%)**, with **84.3%** accuracy in that subset. The remaining fields had **50.6%** accuracy. Corn reached **0.897 F1** and barley reached **0.327 F1**. This supports a field-review workflow where analysts use model scores to prioritize checks. An operational crop inventory needs local evaluation and crop-specific acceptance criteria. [Per-crop results](example/large/per_class.csv)

Contains modified Copernicus Sentinel data 2018. Imagery provided through [Earth Search](https://earth-search.aws.element84.com/v1/). Parcel boundaries and crop labels originate in the [French RPG register (IGN)](https://www.data.gouv.fr/datasets/rpg) and are distributed through BreizhCrops.

## Reproduce the benchmark

Python 3.10 or later. Run the training and inference pipeline on a CPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python prepare_large.py --per-stratum 20000
python benchmark_large.py
python -m unittest discover -s tests -v
```

To train and score separately, run `python benchmark_large.py --fit-only` followed by `python benchmark_large.py --models runs/large`. Evaluation checks the training-split fingerprint before scoring a model bundle.

Data preparation uses HTTP byte ranges and caches completed region-year samples under `data/large/`. The benchmark writes models, metrics by crop and cutoff, per-parcel predictions, and training metadata to `runs/large/`. The complete source ZIP archives are several gigabytes each. The sampler retrieves selected ranges so the full archives need no local storage.

## Score new parcels

Prepare two inputs.

- **Observations CSV** with `parcel_id,doa,QA60,B4,B5,B8,B8A,B11`. Dates use `YYYY-MM-DD`, and bands use consistent Sentinel-2 L1C reflectance units. Supply parcel-level band averages. Multiple observations on a valid day are combined by median before monthly aggregation.
- **Parcel GeoJSON** in WGS84 with polygon or multipolygon geometry and a unique `properties.parcel_id` per feature. Include fields with sparse or missing imagery to make actual coverage measurable.

```bash
python predict_parcels.py \
  --model runs/large/random_forest_month_05.joblib \
  --observations observations.csv \
  --parcels parcels.geojson \
  --cutoff 2018-05-31 \
  --out runs/batch/predictions.geojson
```

The cutoff must be the last day of the trained model's month. Rows after the cutoff are ignored. The batch writes a GeoJSON containing crop predictions, confidence and missing-data status, plus a quality JSON containing coverage, rejected-row counts and runtime. Confidence is the maximum forest class probability and can flag parcels for review via `--low-confidence`. The project does not calibrate confidence as an estimate of real-world correctness. Load model bundles only from trusted training runs.

## Feature and evaluation checks

The models use monthly medians of NDVI, NDRE and NDMI. The cloud screen retains valid acquisitions with QA60 equal to zero. Each model sees observations available through its cutoff. Macro-F1 weights the crop types present in each held-out split equally. Parcels without usable data count as misses, and the reports give each crop's support and the corresponding coverage. The automated checks exercise cutoff and cloud filtering, bad-input handling, model loading, and GeoJSON output with abstention.

## Original pilot

The pilot sampled 1,000 labelled parcels, including 250 in the held-out region. The random forest reached **0.550 macro-F1 by May** and **0.579 by July**. The 1D CNN improved through the year and reached **0.583 in December**. By March, only 76.4% of the test parcels had a valid observation under the QA60 screen. Scores are from one seeded pilot sample.

![Macro-F1 at five cutoffs for the majority baseline, random forest, and 1D CNN](example/season_progress.png)

[Metrics CSV](example/metrics.csv) · [Run configuration](example/run.json)

To reproduce the original 1,000-parcel experiment, run `python prepare_breizhcrops.py` and `python benchmark.py`.

## Data and reference

BreizhCrops publishes the original parcel time series and crop labels. See [the official dataset repository](https://github.com/dl4sits/BreizhCrops) and [Rußwurm et al. (2020)](https://doi.org/10.5194/isprs-archives-XLIII-B2-2020-1545-2020).

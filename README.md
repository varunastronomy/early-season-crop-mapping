# Early-season crop mapping from Sentinel-2

How early in the year can satellite observations identify the crop growing in a field in a region the model has never seen? This project measures the accuracy gained as each additional month of imagery becomes available.

The pilot uses the 2017 BreizhCrops parcel time series from Brittany, France. It compares a majority-class baseline, a random forest on vegetation-index summaries, and a small 1D convolutional network on monthly index sequences.

## First benchmark

The pilot sampled 1,000 labelled parcels, including 250 in the held-out region. The random forest reached **0.550 macro-F1 by May** and **0.579 by July**. The 1D CNN improved through the year and reached **0.583 in December**. By March, only 76.4% of the test parcels had a valid observation under the QA60 screen. Scores are from one seeded pilot sample.

![Macro-F1 at five cutoffs for the majority baseline, random forest, and 1D CNN](example/season_progress.png)

[Metrics CSV](example/metrics.csv) · [Run configuration](example/run.json)

## Run the pilot

Python 3.10+ with CPU PyTorch is sufficient. The data preparation script samples the official archives using HTTP byte ranges, so the pilot does not require downloading four complete regional ZIP files.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python prepare_breizhcrops.py --parcels-per-region 250
python benchmark.py
```

The benchmark writes a score plot, cutoff-level metrics, per-class precision and recall, parcel predictions and run metadata under `runs/pilot/`. For a larger study, provide locally downloaded `classmapping.csv` and the four regional `.csv` and `.zip` files with `--archive-dir`. Use `--parcels-per-region 0` to include every eligible parcel.

## Export a prediction map

The official FRH04 archive supplies the parcel shapes. Join it to the benchmark predictions and open the resulting GeoJSON in QGIS.

```bash
python -m pip install 'pyshp>=3.0' 'pyproj>=3.6'
curl -fL https://breizhcrops.s3.eu-central-1.amazonaws.com/2017/shp/frh04.tar.gz \
  -o data/frh04.tar.gz
python export_map.py --shapes data/frh04.tar.gz --month 7 --model 'Random forest'
```

## Evaluation design

- **Geographic holdout.** Train on FRH01 and FRH02. Select the CNN epoch using FRH03. Evaluate on FRH04.
- **Calendar cutoffs.** Fit a separate model at the end of March, May, July, September and December. Every feature uses data available by that cutoff. The monthly series uses NDVI, NDRE and NDMI medians and marks empty months explicitly. The cloud screen retains parcel observations with QA60 equal to zero.
- **Fixed evaluation cohort.** Macro-F1 weights the crop classes present in the held-out sample equally. Parcels without valid imagery by a cutoff receive a “No observation” prediction and count as misses. Coverage is reported beside the score.
- **Scope.** One year and one French region held out from a sampled benchmark provide a preliminary test of geographic transfer. Calendar cutoffs measure time elapsed in 2017. Crop-specific planting dates and transfer to other years or countries remain open questions.

## Data and reference

BreizhCrops publishes the source parcel time series, crop labels and region definitions. See [the official repository](https://github.com/dl4sits/BreizhCrops) and [Rußwurm et al. (2020)](https://doi.org/10.5194/isprs-archives-XLIII-B2-2020-1545-2020).

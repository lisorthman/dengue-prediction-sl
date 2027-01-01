# Dengue Prediction - Sri Lanka

Forecasting next month's reported dengue cases for each of Sri Lanka's 25
districts from previous months' cases and weather.

## Published dataset

"[Sri Lanka Monthly Dengue and Weather 2019–2021](https://www.kaggle.com/datasets/lisorthman/sri-lanka-monthly-dengue-and-weather-20192021)"
on Kaggle: 900 rows (25 districts × 36 months), CC BY 4.0. See
[DATA_CARD.md](DATA_CARD.md) for the columns, how it was built and its
limitations.

## Data sources

- "[Dengue dataset with weather data 2019-2021](https://www.kaggle.com/datasets/hiruranasinghe/dengue-dataset-with-weather-data-2019-2021)"
  by hiruranasinghe on Kaggle, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Stored unchanged in `data/raw/sri_lanka_dengue_climate_2019_2021.csv`.
- "[Sri Lanka Weather Data for All Districts](https://www.kaggle.com/datasets/tharindumadhusanka9/sri-lanka-weather-data-for-all-districts)"
  by tharindumadhusanka9 on Kaggle (data from open-meteo.com), licensed under
  [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Not stored in
  this repository; download it as described below.
- Optional: "[Sri Lanka Dengue Cases 2010 - 2020](https://www.kaggle.com/datasets/sadaruwan/sri-lanka-dengue-cases-2010-2020)"
  by sadaruwan on Kaggle, marked "© Original Authors". It is used only locally
  and is not stored or published here.

## Setup

Requires Python 3.9 or later.

```bash
git clone https://github.com/lisorthman/dengue-prediction-sl.git
cd dengue-prediction-sl
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Download the weather data

1. Sign in to Kaggle and download
   [Sri Lanka Weather Data for All Districts](https://www.kaggle.com/datasets/tharindumadhusanka9/sri-lanka-weather-data-for-all-districts).
2. Unzip it into `data/raw/archive/`, so you have:

```
data/raw/
├── sri_lanka_dengue_climate_2019_2021.csv   (already in the repository)
├── archive/
│   ├── weatherData.csv
│   └── locationData.csv
└── Dengue_Data (2010-2020).xlsx             (optional, see below)
```

3. Optional: to also build the 2010–2021 dataset, download
   [Sri Lanka Dengue Cases 2010 - 2020](https://www.kaggle.com/datasets/sadaruwan/sri-lanka-dengue-cases-2010-2020)
   and put `Dengue_Data (2010-2020).xlsx` in `data/raw/`. Without it, the
   script builds the 2019–2021 dataset only.

## Build the dataset

From the project folder:

```bash
python src/prepare_data.py
```

This writes to `data/processed/`. Only the open file is committed to this
repository; the full file stays local:

| File | Rows | Notes |
|---|---|---|
| `dengue_monthly_open_2019_2021.csv` | 900 | Open-licence sources only; the published Kaggle file |
| `dengue_monthly_full_2010_2021.csv` | 3,600 | Only if the 2010–2020 file is present; do not publish without the author's permission |

The script prints the row counts, missing values and how well the two dengue
sources agree, and stops with an error if any district or month is missing.

## Train the models

```bash
python src/train.py
```

Uses `data/processed/dengue_monthly_open_2019_2021.csv` by default; pass
`--data` to use another processed file. It trains on 2019–2020 (rows with 3
months of case history: April 2019 to December 2020, 525 rows), tests on the
300 district-months of 2021, and writes:

- `models/`: the CatBoost model, its settings and the typical weather used by the app
- `reports/`: results table, CatBoost tuning table, feature importance, test
  predictions and charts

The target is `log1p(cases)`; scores are in real case counts. CatBoost is
tuned with forward-in-time folds inside 2019–2020 (fit on earlier months,
validate on each of the last three quarters of 2020). Features are defined
once in `src/features.py` and shared with the app.

**How 2021 was used.** 2021 was never used to fit a model or to choose its
settings, but it was scored twice. The first version of CatBoost, which
predicted the case level directly, scored MAE 53.7, RMSE 124.3 and R² 0.806 on
2021. The final version, which starts from last month's cases and learns the
change, was then chosen because it did better on the 2020 validation folds
(MAE 25.5 vs 36.1), not because of its 2021 score.

### Results on 2021

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Same as last month | 52.8 | 139.2 | 0.757 |
| Linear Regression | 51.1 | 130.8 | 0.785 |
| CatBoost | 53.4 | 131.8 | 0.782 |

All three models are close. CatBoost clearly beat "same as last month" during
tuning (validation MAE 25.5 vs 30.8), but not on 2021, when an unusual
outbreak from October to December (national cases rising from about 1,400 to
8,100 a month) was missed by every model.

![Actual vs predicted](reports/actual_vs_predicted.png)
![Monthly totals in 2021](reports/monthly_totals.png)

### Feature importance

CatBoost starts every prediction from last month's cases, so its feature
importance shows what drives the **change** from last month, not the level of
cases. Last month's rain days and rainfall and the time of year matter most;
last month's cases score lower because they are already the starting point.

![Feature importance](reports/feature_importance.png)

## Run the app

```bash
streamlit run app.py
```

It opens at http://localhost:8501. Choose a district and the month to predict,
enter the last three months' reported cases, and optionally adjust the weather
(prefilled with the district's typical values). The app shows the predicted
cases, the change from last month and a chart.

Student project: not for medical or public health decisions.

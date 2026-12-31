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

This writes to `data/processed/` (kept out of git):

| File | Rows | Notes |
|---|---|---|
| `dengue_monthly_open_2019_2021.csv` | 900 | Open-licence sources only; the published Kaggle file |
| `dengue_monthly_full_2010_2021.csv` | 3,600 | Only if the 2010–2020 file is present; do not publish without the author's permission |

The script prints the row counts, missing values and how well the two dengue
sources agree, and stops with an error if any district or month is missing.

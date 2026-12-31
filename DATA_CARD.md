# Sri Lanka Monthly Dengue and Weather 2019–2021

Monthly reported dengue cases for all 25 districts of Sri Lanka, joined with
weather from the previous three months. It is built for forecasting next
month's cases from information already known at the end of the current month.

File: `dengue_monthly_open_2019_2021.csv`

## At a glance

- **Rows:** 900 = 25 districts × 36 months (January 2019 to December 2021)
- **One row:** one district in one calendar month
- **Columns:** 29
- **Target:** `cases`, reported dengue cases in that district and month
- **Total cases:** 105,040 (2019), 31,138 (2020), 35,054 (2021)
- **Cases per row:** 0 to 4,217, mean 190

## Sources

| Data | Source | Licence |
|---|---|---|
| Dengue cases 2019–2021 | "[Dengue dataset with weather data 2019-2021](https://www.kaggle.com/datasets/hiruranasinghe/dengue-dataset-with-weather-data-2019-2021)" by hiruranasinghe, Kaggle | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Daily weather 2018–2021 | "[Sri Lanka Weather Data for All Districts](https://www.kaggle.com/datasets/tharindumadhusanka9/sri-lanka-weather-data-for-all-districts)" by tharindumadhusanka9, Kaggle; data from open-meteo.com | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |

Only the case counts are taken from the dengue dataset. Its weather columns
are not used (see Cleaning, step 3).

This dataset is released under CC BY 4.0. Please credit both the source above
and this dataset.

## Columns

| Column | Meaning | Units |
|---|---|---|
| `district` | District name (official spelling) | text |
| `province` | Province the district is in (9 provinces) | text |
| `year` | Calendar year | 2019–2021 |
| `month` | Calendar month | 1–12 |
| `latitude` | Latitude of the district's weather location | degrees |
| `longitude` | Longitude of the district's weather location | degrees |
| `elevation` | Elevation of the district's weather location | metres |
| `cases` | **Target.** Reported dengue cases in this district and month | count |
| `weather_filled` | 1 if this month's weather was missing and filled in, else 0 (0 in every row) | flag |
| `cases_lag1`, `cases_lag2`, `cases_lag3` | Cases 1, 2 and 3 months earlier | count |
| `cases_lag12` | Cases in the same month one year earlier | count |
| `cases_mean_last3` | Mean of `cases_lag1`–`cases_lag3` | count |
| `temp_mean_lag1`–`lag3` | Mean of daily mean temperature, 1–3 months earlier | °C |
| `temp_min_lag1`–`lag3` | Mean of daily minimum temperature, 1–3 months earlier | °C |
| `temp_max_lag1`–`lag3` | Mean of daily maximum temperature, 1–3 months earlier | °C |
| `rainfall_mm_lag1`–`lag3` | Total rainfall, 1–3 months earlier | mm |
| `rain_days_lag1`–`lag3` | Days with at least 1 mm of rain, 1–3 months earlier | days |

The `lag` number is how many months before the row's month the value comes
from. No column holds the same month's weather, so a model cannot use
information it would not have when forecasting.

## How it was built

The script `src/prepare_data.py` in the project repository produces this file.

1. **District names standardised.** All spellings are mapped to the official
   district names (for example "Mulativu" → "Mullaitivu", "Moneragala" →
   "Monaragala").
2. **Kalmunai counted in Ampara.** Kalmunai is a health area within Ampara
   district. Its cases are included in Ampara, which gives the standard 25
   districts.
3. **Daily weather turned into calendar months.** For each district and month:
   the average of the daily mean, minimum and maximum temperature, total
   rainfall, and the number of rain days. The dengue file's own weather columns
   were dropped because they do not match calendar-month averages calculated
   from the daily weather, and one row (Gampaha, July 2019) had none. The daily
   weather covers every day for every district, so no month is missing.
   Welimada and Bandarawela, which are towns in Badulla district, were left
   out.
4. **Joined** by district, year and month.
5. **Missing weather.** A month with fewer than 21 days of readings would be
   filled with that district's average for the same calendar month in earlier
   years only, and flagged in `weather_filled`. No row needed this.
6. **Previous-month features.** The cases and weather columns above were added,
   each taken from earlier months within the same district.

## Missing values

Weather columns have no missing values: the weather from late 2018 supplies
the earliest lags. The missing values are in the case columns, in the first
months, because no cases from before January 2019 are included:

| Column | Missing | Rows affected |
|---|---|---|
| `cases_lag1` | 25 | January 2019 |
| `cases_lag2` | 50 | January–February 2019 |
| `cases_lag3`, `cases_mean_last3` | 75 | January–March 2019 |
| `cases_lag12` | 300 | all of 2019 |

Drop these rows or use a model that handles missing values, such as CatBoost.

## Limitations

- **Only three years.** 36 months per district is little data for learning
  seasonal patterns, and 2019 holds 61% of all cases.
- **COVID-19 period.** 2020 and 2021 cases are much lower than 2019. Lockdowns
  probably changed mosquito exposure, people's visits to hospitals, and how
  cases were reported, so these years may not represent normal conditions.
- **Reported cases only.** Counts are cases notified to health authorities.
  Mild or untreated infections are missed, and reporting may differ between
  districts.
- **Kalmunai counted in Ampara.** Ampara's numbers cannot be compared directly
  with sources that report Kalmunai separately.
- **One weather location per district.** Each district's weather comes from a
  single point, which may not represent the whole district, especially in
  hilly areas.
- **No humidity.** Humidity is not available from the weather source, so it is
  not included.
- **Small differences from other sources.** Compared with "[Sri Lanka Dengue
  Cases 2010 - 2020](https://www.kaggle.com/datasets/sadaruwan/sri-lanka-dengue-cases-2010-2020)"
  by sadaruwan, 591 of 600 district-months in 2019–2020 were identical and the
  rest differed by 9 cases or fewer. That dataset's 2019 total is 105,049,
  against 105,040 here.

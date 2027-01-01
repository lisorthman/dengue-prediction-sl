"""Clean and join Sri Lankan dengue cases with district weather.

Inputs (data/raw/):
  sri_lanka_dengue_climate_2019_2021.csv  dengue 2019-2021, CC BY 4.0
  Dengue_Data (2010-2020).xlsx            dengue 2010-2020, (c) Original Authors (optional)
  archive/weatherData.csv                 daily weather 2010-2024, CC0
  archive/locationData.csv                weather locations, CC0

Outputs (data/processed/, kept out of git):
  dengue_monthly_open_2019_2021.csv  open-licence sources only, safe to publish
  dengue_monthly_full_2010_2021.csv  adds the 2010-2018 cases (needs the author's
                                     permission before it is published)

Every feature row describes months *before* the target month, so a model never
sees the same month's cases or weather.

Run from the project root:  python src/prepare_data.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/processed")

OPEN_CASES = RAW / "sri_lanka_dengue_climate_2019_2021.csv"
OLD_CASES = RAW / "Dengue_Data (2010-2020).xlsx"
WEATHER = RAW / "archive" / "weatherData.csv"
LOCATIONS = RAW / "archive" / "locationData.csv"

# Step 1: one spelling per district. Every source's spelling maps to the
# official name. Kalmunai is a health division inside Ampara district, so its
# cases are counted under Ampara.
DISTRICT_NAMES = {
    "Anuradapura": "Anuradhapura",
    "Battocolo": "Batticaloa",
    "Kalminai": "Ampara",
    "Kegalla": "Kegalle",
    "Killinochchi": "Kilinochchi",
    "Kilinochchi[1]": "Kilinochchi",
    "Moneragala": "Monaragala",
    "Mulative": "Mullaitivu",
    "Mulativu": "Mullaitivu",
    "N eliya": "Nuwara Eliya",
    "Puttalama": "Puttalam",
    "Rathnapura": "Ratnapura",
    "Vauniya": "Vavuniya",
}
# Weather locations that are towns, not districts (both are in Badulla district,
# which has its own location).
NOT_DISTRICTS = {"Welimada", "Bandarawela"}

WEATHER_COLUMNS = ["temp_mean", "temp_min", "temp_max", "rainfall_mm", "rain_days"]
CASE_LAGS = [1, 2, 3, 12]
WEATHER_LAGS = [1, 2, 3]


def clean_name(name: str) -> str:
    return DISTRICT_NAMES.get(name, name)


def load_open_cases() -> pd.DataFrame:
    """2019-2021 cases. The file's own weather columns are dropped: they are
    do not match calendar-month averages calculated from the daily weather,
    and humidity has no source for other years. Weather comes from the daily archive instead."""
    df = pd.read_csv(OPEN_CASES)
    df["district"] = df["District"].map(clean_name)
    df = df.rename(columns={"Year": "year", "Month": "month", "Cases": "cases"})
    return df[["district", "year", "month", "cases"]]


def load_old_cases() -> pd.DataFrame:
    """2010-2020 cases, with Kalmunai's rows added into Ampara."""
    df = pd.read_excel(OLD_CASES)
    df["district"] = df["City"].map(clean_name)
    df["year"] = df["Date"].dt.year
    df["month"] = df["Date"].dt.month
    df = df.rename(columns={"Value": "cases"})
    return df.groupby(["district", "year", "month"], as_index=False)["cases"].sum()


def combine_cases(open_cases: pd.DataFrame, old_cases: pd.DataFrame | None) -> pd.DataFrame:
    """Use the open file wherever it has data (2019-2021) and the older file
    only for earlier years. Report how well the two agree where they overlap."""
    if old_cases is None:
        return open_cases
    overlap = open_cases.merge(old_cases, on=["district", "year", "month"], suffixes=("", "_old"))
    same = (overlap["cases"] == overlap["cases_old"]).sum()
    biggest = (overlap["cases"] - overlap["cases_old"]).abs().max()
    print(f"Overlap 2019-2020: {same} of {len(overlap)} district-months identical, "
          f"largest difference {biggest} cases; using the open file's values there.")
    earlier = old_cases[old_cases["year"] < open_cases["year"].min()]
    return pd.concat([earlier, open_cases], ignore_index=True)


def load_monthly_weather() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Step 3: daily weather -> one row per district per calendar month."""
    locations = pd.read_csv(LOCATIONS)
    locations["district"] = locations["city_name"].map(clean_name)
    locations = locations[~locations["district"].isin(NOT_DISTRICTS)]

    daily = pd.read_csv(WEATHER)
    daily = daily.merge(locations[["location_id", "district"]], on="location_id")
    daily["date"] = pd.to_datetime(daily["date"], format="%m/%d/%Y")
    daily["year"] = daily["date"].dt.year
    daily["month"] = daily["date"].dt.month
    rain = daily["precipitation_sum (mm)"]
    daily["wet_day"] = rain >= 1.0  # common definition of a rain day

    monthly = daily.groupby(["district", "year", "month"]).agg(
        temp_mean=("temperature_2m_mean (°C)", "mean"),
        temp_min=("temperature_2m_min (°C)", "mean"),
        temp_max=("temperature_2m_max (°C)", "mean"),
        rainfall_mm=("precipitation_sum (mm)", "sum"),
        rain_days=("wet_day", "sum"),
        days=("date", "count"),
    ).reset_index()
    # A month with less than 3 weeks of readings would give misleading totals.
    monthly.loc[monthly["days"] < 21, WEATHER_COLUMNS] = pd.NA
    monthly = monthly.drop(columns="days")

    places = locations[["district", "latitude", "longitude", "elevation"]]
    return monthly, places


def fill_missing_weather(df: pd.DataFrame) -> pd.DataFrame:
    """Step 5: if a district-month has no weather, use that district's average
    for the same calendar month in *earlier* years only, so nothing from the
    future leaks in. A flag column records which rows were filled."""
    df = df.sort_values(["district", "year", "month"]).copy()
    df["weather_filled"] = df[WEATHER_COLUMNS].isna().any(axis=1).astype(int)
    for col in WEATHER_COLUMNS:
        past_mean = df.groupby(["district", "month"])[col].transform(
            lambda s: s.expanding().mean().shift(1)
        )
        df[col] = df[col].fillna(past_mean)
    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Step 6: features from previous months only. The data has one row per
    district per month with no gaps, so shift(k) within a district means
    'k months earlier'."""
    df = df.sort_values(["district", "year", "month"]).copy()
    by_district = df.groupby("district")
    for k in CASE_LAGS:
        df[f"cases_lag{k}"] = by_district["cases"].shift(k)
    df["cases_mean_last3"] = df[["cases_lag1", "cases_lag2", "cases_lag3"]].mean(axis=1, skipna=False)
    for col in WEATHER_COLUMNS:
        for k in WEATHER_LAGS:
            df[f"{col}_lag{k}"] = by_district[col].shift(k)
    # Remove same-month weather so it cannot be used by mistake.
    return df.drop(columns=WEATHER_COLUMNS)


def build(cases: pd.DataFrame, monthly: pd.DataFrame, places: pd.DataFrame,
          provinces: pd.DataFrame) -> pd.DataFrame:
    # Step 4: join on district + year + month. Weather starts in 2010, so the
    # lagged weather for the first months of 2019 comes from late 2018.
    df = monthly.merge(cases, on=["district", "year", "month"], how="left")
    df = fill_missing_weather(df)
    df = add_lag_features(df)
    # Keep only months that have a case count (the target).
    df = df[df["cases"].notna()]
    df["cases"] = df["cases"].astype(int)
    lagged_weather = [c for c in df.columns if c.split("_lag")[0] in WEATHER_COLUMNS]
    df[lagged_weather + ["cases_mean_last3"]] = df[lagged_weather + ["cases_mean_last3"]].round(2)
    df = df.merge(places, on="district").merge(provinces, on="district")
    front = ["district", "province", "year", "month", "latitude", "longitude", "elevation", "cases"]
    df = df[front + [c for c in df.columns if c not in front]]
    return df.sort_values(["year", "month", "district"]).reset_index(drop=True)


def check(df: pd.DataFrame, name: str, expected_districts: int = 25) -> None:
    n_districts = df["district"].nunique()
    n_months = df[["year", "month"]].drop_duplicates().shape[0]
    assert n_districts == expected_districts, f"{name}: {n_districts} districts"
    assert len(df) == n_districts * n_months, f"{name}: gaps in the district-month grid"
    assert not df.duplicated(["district", "year", "month"]).any(), f"{name}: duplicates"
    print(f"\n{name}: {len(df)} rows = {n_districts} districts x {n_months} months "
          f"({df['year'].min()}-{df['year'].max()}), {df.shape[1]} columns")
    missing = df.isna().sum()
    missing = missing[missing > 0]
    print("Missing values:" if len(missing) else "Missing values: none")
    for col, n in missing.items():
        print(f"  {col:<20} {n:>5}")
    print(f"Weather rows filled: {int(df['weather_filled'].sum())}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    monthly, places = load_monthly_weather()
    raw_open = pd.read_csv(OPEN_CASES)
    print(f"Open dengue file: {len(raw_open)} rows, "
          f"{raw_open[['Temp_avg', 'Precipitation_avg', 'Humidity_avg']].isna().any(axis=1).sum()} "
          "with no weather (replaced by archive weather)")
    provinces = raw_open.assign(district=raw_open["District"].map(clean_name))[
        ["district", "Province"]].drop_duplicates().rename(columns={"Province": "province"})
    provinces["province"] = provinces["province"].str.title()  # "North central" -> "North Central"

    open_cases = load_open_cases()
    open_df = build(open_cases, monthly, places, provinces)
    check(open_df, "Open dataset")
    open_df.to_csv(OUT / "dengue_monthly_open_2019_2021.csv", index=False)

    if OLD_CASES.exists():
        old_cases = load_old_cases()
        print(f"\n2010-2020 dengue file: {old_cases['district'].nunique()} districts after "
              f"merging Kalmunai into Ampara")
        full_df = build(combine_cases(open_cases, old_cases), monthly, places, provinces)
        check(full_df, "Full dataset")
        full_df.to_csv(OUT / "dengue_monthly_full_2010_2021.csv", index=False)
    else:
        print(f"\n{OLD_CASES} not found: built the open dataset only.")


if __name__ == "__main__":
    main()

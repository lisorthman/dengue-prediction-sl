"""Train and compare dengue forecasting models.

Models, all scored on the same test rows:
  1. Same as last month  - predicts last month's cases (no learning)
  2. Linear Regression   - straight-line model on the same features
  3. CatBoost            - gradient-boosted trees, tuned on the training years

The target is log1p(cases); every score is reported in real case counts.
The test year is never used for training or tuning.

Run from the project root:
  python src/train.py
  python src/train.py --data data/processed/dengue_monthly_full_2010_2021.csv
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save charts to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import (CATEGORICAL, FEATURES, NUMERIC, WEATHER, make_features,
                      predict_cases, start_point, to_cases)

DEFAULT_DATA = "data/processed/dengue_monthly_open_2019_2021.csv"
MODELS = Path("models")
REPORTS = Path("reports")
SEED = 42

# Small grid: with ~500 training rows, shallow trees and strong regularisation
# are the main guards against overfitting. "offset" decides whether CatBoost
# starts from last month's cases and learns only the change (True), or
# predicts the level from scratch (False).
PARAM_GRID = {
    "offset": [False, True],
    "depth": [3, 4, 6],
    "learning_rate": [0.03, 0.1],
    "l2_leaf_reg": [1, 3, 10],
}
MAX_ITERATIONS = 2000
EARLY_STOPPING = 100


def scores(actual, predicted) -> dict:
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": r2_score(actual, predicted),
    }


def time_folds(train: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Validation folds inside the training years, always forward in time:
    fit on everything before a quarter, validate on that quarter. Uses the
    last three quarters of the training period."""
    t = train["year"] * 12 + train["month"] - 1
    last = t.max()
    folds = []
    for start in (last - 8, last - 5, last - 2):
        fit = (t < start).to_numpy()
        val = ((t >= start) & (t < start + 3)).to_numpy()
        folds.append((fit, val))
    return folds


def catboost(params: dict, iterations: int) -> CatBoostRegressor:
    tree_params = {k: v for k, v in params.items() if k != "offset"}
    return CatBoostRegressor(
        iterations=iterations, loss_function="RMSE", random_seed=SEED,
        verbose=False, allow_writing_files=False, **tree_params,
    )


def pool(rows: pd.DataFrame, offset: bool, y=None) -> Pool:
    return Pool(make_features(rows), y, cat_features=CATEGORICAL,
                baseline=start_point(rows) if offset else None)


def tune_catboost(train: pd.DataFrame, y: pd.Series, folds) -> tuple[dict, int, pd.DataFrame]:
    """Try every setting in PARAM_GRID on the time folds. Early stopping on
    each fold finds a good number of trees; the setting with the lowest mean
    MAE (in cases) wins, and its average tree count is used for the final fit."""
    rows = []
    keys = list(PARAM_GRID)
    for values in itertools.product(*PARAM_GRID.values()):
        params = dict(zip(keys, values))
        fold_mae, trees = [], []
        for fit, val in folds:
            off = params["offset"]
            model = catboost(params, MAX_ITERATIONS)
            model.fit(
                pool(train[fit], off, y[fit]),
                eval_set=pool(train[val], off, y[val]),
                early_stopping_rounds=EARLY_STOPPING,
            )
            predicted = predict_cases(model, train[val], off)
            fold_mae.append(mean_absolute_error(train["cases"][val], predicted))
            trees.append(model.get_best_iteration() + 1)
        rows.append({**params, "val_MAE": np.mean(fold_mae), "trees": int(np.mean(trees))})
    table = pd.DataFrame(rows).sort_values("val_MAE").reset_index(drop=True)
    best = table.iloc[0]
    types = {"offset": bool, "depth": int, "learning_rate": float, "l2_leaf_reg": float}
    return {k: types[k](best[k]) for k in keys}, int(best["trees"]), table


def linear_regression():
    encode = ColumnTransformer([
        ("district", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("numbers", StandardScaler(), NUMERIC),
    ])
    return make_pipeline(encode, LinearRegression())


def typical_weather(df: pd.DataFrame) -> pd.DataFrame:
    """Average weather per district and calendar month, for the app's
    prefilled inputs. A row's lag-1 weather is the previous month's weather,
    so it is filed under that previous month. Training years only."""
    prev_month = (df["month"] - 2) % 12 + 1
    table = df.assign(calendar_month=prev_month)
    table = table.rename(columns={f"{w}_lag1": w for w in WEATHER})
    return (table.groupby(["district", "calendar_month"])[WEATHER].mean().round(2)
            .reset_index().rename(columns={"calendar_month": "month"}))


def save_charts(test: pd.DataFrame, predictions: dict, importance: pd.Series, year: int) -> None:
    # Actual vs predicted, one panel per model, same axes.
    top = max(test["cases"].max(), max(p.max() for p in predictions.values())) * 1.05
    fig, axes = plt.subplots(1, len(predictions), figsize=(5 * len(predictions), 4.6),
                             sharex=True, sharey=True)
    for ax, (name, pred) in zip(axes, predictions.items()):
        ax.scatter(test["cases"], pred, s=14, alpha=0.6, color="#2a6f97")
        ax.plot([0, top], [0, top], color="#999", lw=1, ls="--")
        mae = mean_absolute_error(test["cases"], pred)
        ax.set_title(f"{name}\nMAE {mae:.1f} cases")
        ax.set_xlabel(f"Actual cases ({year})")
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Predicted cases")
    fig.suptitle(f"Actual vs predicted dengue cases, district-months in {year} "
                 "(dashed line = perfect)")
    fig.tight_layout()
    fig.savefig(REPORTS / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    # National monthly totals over the test year.
    monthly = test.assign(**{n: p for n, p in predictions.items()}).groupby("month")
    totals = monthly[["cases", *predictions]].sum()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(totals.index, totals["cases"], color="black", lw=2.5, marker="o", label="Actual")
    for name, color in zip(predictions, ["#e07a5f", "#81b29a", "#2a6f97"]):
        ax.plot(totals.index, totals[name], lw=1.6, marker=".", color=color, label=name)
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("Month")
    ax.set_ylabel("Cases, all 25 districts")
    ax.set_title(f"Sri Lanka monthly dengue cases in {year}: actual vs predicted")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "monthly_totals.png", dpi=150)
    plt.close(fig)

    # CatBoost feature importance.
    imp = importance.sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(imp) + 1))
    ax.barh(imp.index, imp.values, color="#2a6f97")
    ax.set_xlabel("Importance (% of total)")
    ax.set_title("CatBoost feature importance\n(what drives the change from last month's cases)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS / "feature_importance.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default=DEFAULT_DATA, help=f"input CSV (default: {DEFAULT_DATA})")
    parser.add_argument("--test-year", type=int, default=2021, help="year held out for testing")
    args = parser.parse_args()
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)

    df = pd.read_csv(args.data)
    print(f"Loaded {len(df)} rows from {args.data}")
    train_all = df[df["year"] < args.test_year]

    # Rows need 3 months of case history; cases_lag12, year and weather_filled
    # are not features (see features.py for what is used).
    df = df.dropna(subset=["cases_lag1", "cases_lag2", "cases_lag3"]).copy()
    train = df[df["year"] < args.test_year].reset_index(drop=True)
    test = df[df["year"] == args.test_year].reset_index(drop=True)
    period = f"{train['year'].min()}-{train['month'].iloc[0]:02d} to {args.test_year - 1}-12"
    print(f"Train: {len(train)} rows ({period}); test: {len(test)} rows ({args.test_year})")

    X_train, X_test = make_features(train), make_features(test)
    y_train = np.log1p(train["cases"])

    # Tune CatBoost inside the training years only.
    folds = time_folds(train)
    best_params, trees, tuning = tune_catboost(train, y_train, folds)
    baseline_val = np.mean([mean_absolute_error(train["cases"][v], train["cases_lag1"][v])
                            for _, v in folds])
    print(f"\nTuning on {len(folds)} time folds inside the training years "
          f"({len(tuning)} settings tried)")
    print(f"Best: {best_params}, {trees} trees, validation MAE {tuning['val_MAE'].iloc[0]:.1f} "
          f"(same-as-last-month on the same folds: {baseline_val:.1f})")

    # Final fits on all training rows, then one look at the test year.
    model = catboost(best_params, trees).fit(pool(train, best_params["offset"], y_train))
    linear = linear_regression().fit(X_train, y_train)
    predictions = {
        "Same as last month": test["cases_lag1"].to_numpy(dtype=float),
        "Linear Regression": to_cases(linear.predict(X_test)),
        "CatBoost": predict_cases(model, test, best_params["offset"]),
    }
    results = pd.DataFrame({name: scores(test["cases"], p) for name, p in predictions.items()}).T
    results.index.name = "Model"
    print(f"\nTest results, {len(test)} district-months in {args.test_year} (real case counts):")
    print(results.round(3).to_string())

    importance = pd.Series(model.get_feature_importance(), index=FEATURES).sort_values(ascending=False)

    # Save everything.
    model.save_model(str(MODELS / "catboost_dengue.cbm"))
    info = {
        "data": args.data,
        "features": FEATURES,
        "categorical": CATEGORICAL,
        "target": "log1p(cases)",
        "train_period": period,
        "test_year": args.test_year,
        "params": best_params,
        "iterations": trees,
        "districts": sorted(df["district"].unique()),
        "test_results": results.round(3).to_dict(orient="index"),
    }
    (MODELS / "model_info.json").write_text(json.dumps(info, indent=2))
    typical_weather(train_all).to_csv(MODELS / "typical_weather.csv", index=False)

    results.round(3).to_csv(REPORTS / "results.csv")
    lines = [f"Test: {len(test)} district-months in {args.test_year}; trained on {period}.", "",
             "| Model | MAE | RMSE | R2 |", "|---|---:|---:|---:|"]
    lines += [f"| {m} | {r.MAE:.1f} | {r.RMSE:.1f} | {r.R2:.3f} |" for m, r in results.iterrows()]
    (REPORTS / "results.md").write_text("\n".join(lines) + "\n")
    tuning.round(3).to_csv(REPORTS / "catboost_tuning.csv", index=False)
    (REPORTS / "best_params.json").write_text(json.dumps({**best_params, "iterations": trees}, indent=2))
    (importance.round(2)).rename("importance").to_csv(REPORTS / "feature_importance.csv")
    test[["district", "year", "month", "cases"]].assign(
        **{n: np.round(p, 1) for n, p in predictions.items()}
    ).to_csv(REPORTS / "predictions.csv", index=False)
    save_charts(test, predictions, importance, args.test_year)

    print("\nTop 5 CatBoost features:")
    print(importance.head().round(1).to_string())
    print(f"\nSaved model to {MODELS}/ and results, tuning, importance and charts to {REPORTS}/")


if __name__ == "__main__":
    main()

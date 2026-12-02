from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

CLEANED_FILE = DATA_DIR / "water_hourly_cleaned_all.csv"
PREDICTIONS_FILE = DATA_DIR / "walkforward_predictions_all.csv"
METRICS_FILE = DATA_DIR / "walkforward_metrics_all.csv"
SUMMARY_FILE = DATA_DIR / "household_dashboard_summary.csv"
ALERTS_FILE = DATA_DIR / "alerts_walkforward_all.csv"


def load_sources():
    required_files = [
        CLEANED_FILE,
        PREDICTIONS_FILE,
        METRICS_FILE,
        SUMMARY_FILE,
        ALERTS_FILE,
    ]

    missing_files = [
        str(file.name)
        for file in required_files
        if not file.exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Missing data files in C:\\watertwin\\data: "
            + ", ".join(missing_files)
        )

    usage = pd.read_csv(CLEANED_FILE)
    usage["timestamp_utc"] = pd.to_datetime(
        usage["timestamp_utc"],
        utc=True,
    )
    usage["timestamp"] = usage["timestamp_utc"].dt.tz_convert(
        "Europe/Berlin"
    )
    usage["consumption_litres"] = pd.to_numeric(
        usage["consumption_litres"],
        errors="coerce",
    )
    usage = usage[
        usage["valid_hour"].eq(True)
        & usage["consumption_litres"].notna()
    ].copy()

    predictions = pd.read_csv(PREDICTIONS_FILE)
    predictions["timestamp_utc"] = pd.to_datetime(
        predictions["timestamp_utc"],
        utc=True,
    )
    predictions["timestamp"] = predictions["timestamp_utc"].dt.tz_convert(
        "Europe/Berlin"
    )

    metrics = pd.read_csv(METRICS_FILE)
    summary = pd.read_csv(SUMMARY_FILE)

    alerts = pd.read_csv(ALERTS_FILE)
    alerts["timestamp_utc"] = pd.to_datetime(
        alerts["timestamp_utc"],
        utc=True,
    )
    alerts["timestamp"] = alerts["timestamp_utc"].dt.tz_convert(
        "Europe/Berlin"
    )

    return {
        "usage": usage,
        "predictions": predictions,
        "metrics": metrics,
        "summary": summary,
        "alerts": alerts,
    }


def filter_scope(sources, selected_household):
    if selected_household == "All households":
        return sources

    return {
        "usage": sources["usage"][
            sources["usage"]["household"].eq(selected_household)
        ].copy(),
        "predictions": sources["predictions"][
            sources["predictions"]["household"].eq(selected_household)
        ].copy(),
        "metrics": sources["metrics"][
            sources["metrics"]["household"].eq(selected_household)
        ].copy(),
        "summary": sources["summary"][
            sources["summary"]["household"].eq(selected_household)
        ].copy(),
        "alerts": sources["alerts"][
            sources["alerts"]["household"].eq(selected_household)
        ].copy(),
    }


def aggregate_usage(usage):
    return (
        usage.groupby("timestamp", as_index=False)
        .agg(
            actual_litres=("consumption_litres", "sum"),
            household_count=("household", "nunique"),
        )
        .sort_values("timestamp")
    )


def aggregate_forecasts(predictions):
    return (
        predictions.groupby("timestamp", as_index=False)
        .agg(
            actual_litres=("actual_litres", "sum"),
            rf_prediction_litres=("rf_prediction_litres", "sum"),
            baseline_lag24_litres=("baseline_lag24_litres", "sum"),
            household_count=("household", "nunique"),
        )
        .sort_values("timestamp")
    )


def calculate_metrics(predictions):
    if len(predictions) == 0:
        return None

    actual = predictions["actual_litres"]
    predicted = predictions["rf_prediction_litres"]
    baseline = predictions["baseline_lag24_litres"]

    mae = (actual - predicted).abs().mean()
    rmse = ((actual - predicted) ** 2).mean() ** 0.5
    baseline_mae = (actual - baseline).abs().mean()
    baseline_rmse = ((actual - baseline) ** 2).mean() ** 0.5

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "baseline_mae": float(baseline_mae),
        "baseline_rmse": float(baseline_rmse),
        "mae_improvement": float(
            100 * (1 - mae / baseline_mae)
        ),
        "rmse_improvement": float(
            100 * (1 - rmse / baseline_rmse)
        ),
    }


def calculate_coverage(summary):
    if len(summary) == 0:
        return None

    valid_hours = summary["valid_hours"].sum()
    total_hours = summary["total_hours"].sum()

    return {
        "valid_hours": int(valid_hours),
        "invalid_hours": int(summary["invalid_hours"].sum()),
        "coverage_percent": float(100 * valid_hours / total_hours),
        "glitch_hours": int(summary["temporary_glitch_hours"].sum()),
    }

import os
import json
import pandas as pd
import numpy as np
from part_a_ingest import fetch_all


def _imputation_experiment(tickets, seed=42):
    """Evaluate imputers by masking observed resolution times; never report preset scores."""
    if "resolution_hours" not in tickets.columns:
        return []
    values = pd.to_numeric(tickets["resolution_hours"], errors="coerce")
    valid = values.replace([np.inf, -np.inf], np.nan).dropna()
    if len(valid) < 5:
        return []
    rng = np.random.default_rng(seed)
    positions = valid.index.to_numpy()
    holdout_n = max(1, int(round(len(positions) * 0.2)))
    holdout_idx = rng.choice(positions, size=min(holdout_n, len(positions)), replace=False)
    truth = values.loc[holdout_idx]
    observed = tickets.copy()
    observed["_resolution_numeric"] = values
    observed.loc[holdout_idx, "_resolution_numeric"] = np.nan

    predictions = {}
    predictions["global_mean"] = pd.Series(
        observed["_resolution_numeric"].mean(), index=holdout_idx)
    predictions["global_median"] = pd.Series(
        observed["_resolution_numeric"].median(), index=holdout_idx)

    if "city" in observed.columns:
        medians = observed.groupby("city")["_resolution_numeric"].median()
        global_median = observed["_resolution_numeric"].median()
        predictions["city_median"] = observed.loc[holdout_idx, "city"].map(medians).fillna(global_median)

    rows = []
    for strategy, predicted in predictions.items():
        predicted = pd.to_numeric(predicted, errors="coerce")
        valid_pair = pd.concat([truth.rename("actual"), predicted.rename("predicted")], axis=1).dropna()
        if valid_pair.empty:
            continue
        errors = valid_pair["predicted"] - valid_pair["actual"]
        rows.append({
            "column": "resolution_hours",
            "strategy": strategy,
            "evaluation": "random_holdout_20_percent",
            "n_evaluated": len(valid_pair),
            "mae": float(errors.abs().mean()),
            "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        })
    return rows


def clean_data():
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    data = fetch_all()
    for key, filename in (("plans", "plans.csv"), ("agents", "agents.csv"),
                          ("subscribers", "subscribers.csv"), ("tickets", "tickets.csv"),
                          ("monthly_usage", "monthly_usage.csv")):
        frame = data[key]
        if frame.empty:
            continue
        if key == "subscribers" and "subscriber_id" in frame.columns:
            frame = frame.drop_duplicates(subset=["subscriber_id"], keep="first").copy()
        elif key == "tickets" and "ticket_id" in frame.columns:
            frame = frame.drop_duplicates(subset=["ticket_id"], keep="first").copy()
        elif key == "monthly_usage":
            frame = frame.drop_duplicates().copy()
        frame.to_csv(os.path.join("data/clean", filename), index=False)

    experiment = _imputation_experiment(data["tickets"])
    pd.DataFrame(experiment, columns=[
        "column", "strategy", "evaluation", "n_evaluated", "mae", "rmse"
    ]).to_csv("outputs/imputation_experiment.csv", index=False)

    print("Part A cleaning complete; imputation metrics use a held-out sample.")


if __name__ == "__main__":
    clean_data()

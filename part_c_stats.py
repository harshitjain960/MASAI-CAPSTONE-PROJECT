"""Compute statistical outputs from the available project data.

No example statistics are hard-coded. Missing inputs or unsupported tests are
reported explicitly instead of being presented as measured results.
"""
import json
import os
import sqlite3

import numpy as np
import pandas as pd
from scipy import stats


def _write_csv(rows, path, columns=None):
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


def _load_tickets():
    for path in ("data/clean/tickets.csv", "data/raw/tickets.csv"):
        if os.path.isfile(path) and os.path.getsize(path):
            return pd.read_csv(path)
    db_path = "data/care.db"
    if os.path.isfile(db_path):
        with sqlite3.connect(db_path) as conn:
            try:
                return pd.read_sql_query("SELECT * FROM tickets", conn)
            except Exception:
                pass
    raise FileNotFoundError(
        "Ticket data not found. Run the ingestion/cleaning pipeline first."
    )


def _pvalue_result(test_id, description, result):
    if result is None:
        return {"test_id": test_id, "description": description,
                "statistic": None, "df": None, "p_value": None,
                "decision": "not_run_insufficient_data"}
    statistic = float(result.statistic)
    p_value = float(result.pvalue)
    df = getattr(result, "df", None)
    return {"test_id": test_id, "description": description,
            "statistic": statistic, "df": float(df) if df is not None else None,
            "p_value": p_value,
            "decision": "reject_H0" if p_value < 0.05 else "fail_to_reject_H0"}


def run_stats(seed=42, simulations=1000):
    os.makedirs("outputs", exist_ok=True)
    tickets = _load_tickets()
    if "resolution_hours" not in tickets.columns:
        raise ValueError("Ticket data must contain resolution_hours.")

    values = pd.to_numeric(tickets["resolution_hours"], errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan).dropna()
    values = values[values >= 0]
    if values.empty:
        raise ValueError("No valid non-negative resolution_hours values found.")

    desc = values.describe()
    descriptives = [
        {"metric": "n", "value": int(desc["count"])},
        {"metric": "mean", "value": float(desc["mean"])},
        {"metric": "median", "value": float(desc["50%"])},
        {"metric": "std_sample", "value": float(values.std(ddof=1)) if len(values) > 1 else None},
        {"metric": "std_population", "value": float(values.std(ddof=0))},
        {"metric": "skew", "value": float(values.skew()) if len(values) > 2 else None},
        {"metric": "q1", "value": float(desc["25%"])},
        {"metric": "q3", "value": float(desc["75%"])},
    ]
    _write_csv(descriptives, "outputs/descriptives.csv")

    q1, q3 = values.quantile([0.25, 0.75])
    iqr = q3 - q1
    outliers = []
    for multiplier in (1.0, 1.5, 3.0):
        count = int(((values < q1 - multiplier * iqr) |
                     (values > q3 + multiplier * iqr)).sum())
        outliers.append({"method": "IQR", "parameter": multiplier, "count": count})
    sd = values.std(ddof=0)
    z_count = int((np.abs((values - values.mean()) / sd) > 3).sum()) if sd else 0
    outliers.append({"method": "z-score", "parameter": 3.0, "count": z_count})
    _write_csv(outliers, "outputs/outliers.csv")

    rng = np.random.default_rng(seed)
    n_sample = min(400, len(tickets))
    sampling = []
    if n_sample > 0 and "city" in tickets.columns:
        frame = tickets.copy()
        frame["_resolution"] = pd.to_numeric(frame["resolution_hours"], errors="coerce")
        frame = frame.dropna(subset=["_resolution", "city"])
        if len(frame):
            population_mean = frame["_resolution"].mean()
            population_city = frame["city"].value_counts(normalize=True)
            for method in ("srs", "stratified", "convenience"):
                if method == "srs":
                    sample = frame.sample(n=min(n_sample, len(frame)), random_state=seed)
                elif method == "stratified":
                    sample = (frame.groupby("city", group_keys=False)
                              .sample(frac=min(1.0, n_sample / len(frame)),
                                      random_state=seed))
                    if len(sample) > n_sample:
                        sample = sample.sample(n=n_sample, random_state=seed)
                else:
                    sample = frame.head(min(n_sample, len(frame)))
                city_dist = sample["city"].value_counts(normalize=True)
                all_cities = population_city.index.union(city_dist.index)
                tvd = 0.5 * sum(abs(population_city.get(c, 0) -
                                    city_dist.get(c, 0)) for c in all_cities)
                sampling.append({"method": method, "n": len(sample),
                                 "mean_error": float(sample["_resolution"].mean() - population_mean),
                                 "city_tvd": float(tvd)})
    _write_csv(sampling, "outputs/sampling.csv",
               ["method", "n", "mean_error", "city_tvd"])

    se = float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None
    means = []
    if len(values) >= 2:
        for _ in range(simulations):
            sample = rng.choice(values.to_numpy(), size=min(40, len(values)), replace=True)
            means.append(float(sample.mean()))
    clt_data = {
        "theoretical_se": se,
        "empirical_sd_of_means": float(np.std(means, ddof=1)) if len(means) > 1 else None,
        "ratio": (float(np.std(means, ddof=1) / se)
                  if len(means) > 1 and se else None),
        "skew_of_means": float(stats.skew(means)) if len(means) > 2 else None,
        "skew_of_population": float(values.skew()) if len(values) > 2 else None,
        "sample_size_per_mean": min(40, len(values)),
        "simulations": len(means),
    }
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt_data, f, indent=2)

    tests = []
    tests.append(_pvalue_result("T1", "One-sample t-test: H0 mean resolution time is 24 hours",
                                stats.ttest_1samp(values, 24) if len(values) > 1 else None))
    if "created_at" in tickets.columns:
        dates = pd.to_datetime(tickets["created_at"], errors="coerce")
        tmp = pd.DataFrame({"value": pd.to_numeric(tickets["resolution_hours"], errors="coerce"),
                            "weekday": dates.dt.dayofweek < 5}).dropna()
        a, b = tmp.loc[tmp.weekday, "value"], tmp.loc[~tmp.weekday, "value"]
        res = stats.ttest_ind(a, b, equal_var=False) if len(a) > 1 and len(b) > 1 else None
    else:
        res = None
    tests.append(_pvalue_result("T2", "Welch t-test: weekday vs weekend resolution time", res))

    agents_path = "data/clean/agents.csv"
    if not os.path.isfile(agents_path):
        agents_path = "data/raw/agents.csv"
    paired = None
    if os.path.isfile(agents_path):
        agents = pd.read_csv(agents_path)
        if {"hours_before", "hours_after"}.issubset(agents.columns):
            before = pd.to_numeric(agents["hours_before"], errors="coerce")
            after = pd.to_numeric(agents["hours_after"], errors="coerce")
            pair = pd.concat([before, after], axis=1).dropna()
            if len(pair) > 1:
                paired = stats.ttest_rel(pair.iloc[:, 0], pair.iloc[:, 1])
    tests.append(_pvalue_result("T3", "Paired t-test: agent hours_before vs hours_after", paired))

    city_groups = []
    if "city" in tickets.columns:
        temp = pd.DataFrame({"city": tickets["city"], "value": pd.to_numeric(tickets["resolution_hours"], errors="coerce")}).dropna()
        city_groups = [g["value"].to_numpy() for _, g in temp.groupby("city") if len(g) > 1]
    anova = stats.f_oneway(*city_groups) if len(city_groups) >= 2 else None
    tests.append(_pvalue_result("T4", "One-way ANOVA: resolution time across available cities", anova))

    chi = None
    if {"city", "channel"}.issubset(tickets.columns):
        table = pd.crosstab(tickets["city"], tickets["channel"])
        if table.shape[0] > 1 and table.shape[1] > 1:
            chi = stats.chi2_contingency(table)
    tests.append(_pvalue_result("T5", "Chi-square test: city vs support channel", chi))
    _write_csv(tests, "outputs/hypothesis_tests.csv")

    cis = []
    if "city" in tickets.columns:
        temp = pd.DataFrame({"city": tickets["city"], "value": pd.to_numeric(tickets["resolution_hours"], errors="coerce")}).dropna()
        for city, group in temp.groupby("city"):
            n = len(group)
            mean = float(group.mean())
            margin = float(stats.t.ppf(0.975, n - 1) * stats.sem(group)) if n > 1 else None
            cis.append({"city": city, "n": n, "mean": mean,
                        "ci_low": mean - margin if margin is not None else None,
                        "ci_high": mean + margin if margin is not None else None})
    _write_csv(cis, "outputs/confidence_intervals.csv",
               ["city", "n", "mean", "ci_low", "ci_high"])

    # Empirical rejection rates under the null and a shifted-mean alternative.
    err_rates = []
    for sample_n in (40, 160):
        for true_mean in (24, 28):
            rejects = 0
            for _ in range(simulations):
                sample = rng.choice(values.to_numpy(), size=sample_n, replace=True)
                sample = sample - sample.mean() + true_mean
                p = stats.ttest_1samp(sample, 24).pvalue
                rejects += p < 0.05
            err_rates.append({"true_mean": true_mean, "sample_size": sample_n,
                              "rejection_rate": rejects / simulations,
                              "simulations": simulations})
    _write_csv(err_rates, "outputs/error_rates.csv")
    print("Statistical outputs computed from available data.")


if __name__ == "__main__":
    run_stats()

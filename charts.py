"""Create charts only from supplied or persisted project data; never invent fallback rows."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _prepare_tickets_df(tickets_df=None):
    if tickets_df is None:
        path = "data/clean/tickets.csv"
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Ticket data not found: {path}. Run the data pipeline first.")
        tickets_df = pd.read_csv(path)
    if tickets_df.empty:
        raise ValueError("Ticket data is empty; charts cannot be generated.")
    df = tickets_df.copy()

    if "city" not in df.columns:
        subs_path = "data/clean/subscribers.csv"
        if os.path.isfile(subs_path) and "subscriber_id" in df.columns:
            subscribers = pd.read_csv(subs_path)
            if {"subscriber_id", "city"}.issubset(subscribers.columns):
                df = df.merge(subscribers[["subscriber_id", "city"]].drop_duplicates("subscriber_id"),
                              on="subscriber_id", how="left")
    if "city" not in df.columns or df["city"].notna().sum() == 0:
        raise ValueError("Ticket data has no usable city field.")
    if "resolution_hours" not in df.columns:
        raise ValueError("Ticket data is missing resolution_hours.")
    df["resolution_hours"] = pd.to_numeric(df["resolution_hours"], errors="coerce")
    df.loc[~np.isfinite(df["resolution_hours"]), "resolution_hours"] = np.nan
    return df


def chart_city_bar(tickets_df=None):
    df = _prepare_tickets_df(tickets_df)
    counts = df["city"].dropna().value_counts()
    if counts.empty:
        raise ValueError("No city values are available for the city chart.")
    fig, ax = plt.subplots(figsize=(8, 5))
    counts.plot(kind="bar", ax=ax, color="#1f77b4")
    ax.set_title("Ticket Volume Across Cities (2026)")
    ax.set_xlabel("City")
    ax.set_ylabel("Number of Tickets")
    ax.set_ylim(bottom=0)
    plt.tight_layout()
    return fig


def chart_resolution_hist(tickets_df=None):
    df = _prepare_tickets_df(tickets_df)
    values = df["resolution_hours"].dropna()
    if values.empty:
        raise ValueError("No valid resolution_hours values are available for the histogram.")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(values, bins=15, color="#2ca02c", edgecolor="black")
    ax.set_title("Distribution of Ticket Resolution Time (2026)")
    ax.set_xlabel("Resolution Hours")
    ax.set_ylabel("Frequency")
    plt.tight_layout()
    return fig


def chart_corr_heatmap(df=None):
    if df is None:
        path = "outputs/subscriber_features.csv"
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Feature data not found: {path}. Run reconciliation first.")
        df = pd.read_csv(path)
    if df.empty:
        raise ValueError("Feature data is empty; correlation cannot be calculated.")
    numeric = df.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    numeric = numeric.dropna(axis=1, how="all")
    if numeric.shape[1] == 0:
        raise ValueError("Feature data contains no numeric columns for correlation.")
    corr = numeric.corr().fillna(0)
    fig, ax = plt.subplots(figsize=(8, 6))
    cax = ax.matshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    fig.colorbar(cax)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="left")
    ax.set_yticklabels(corr.columns)
    ax.set_title("Correlation Heatmap of Subscriber Features (2026)")
    plt.tight_layout()
    return fig

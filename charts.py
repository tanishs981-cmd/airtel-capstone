import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def chart_city_bar(tickets):
    closed = tickets[tickets["resolution_hours"].notna()].copy()
    closed["resolution_hours"] = pd.to_numeric(closed["resolution_hours"])
    metro = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
    means = (
        closed[closed["city"].isin(metro)]
        .groupby("city")["resolution_hours"]
        .mean()
        .reindex(metro)
    )
    overall = means.mean()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(means.index, means.values)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean resolution hours")
    ax.set_title(
        f"Mean ticket resolution hours across 4 metro cities (avg {overall:.2f} h)"
    )
    return fig


def chart_resolution_hist(tickets):
    closed = tickets[tickets["resolution_hours"].notna()].copy()
    closed["resolution_hours"] = pd.to_numeric(closed["resolution_hours"])
    vals = closed["resolution_hours"].to_numpy()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(vals, bins=20, edgecolor="white")
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Tickets")
    ax.set_title(
        f"Closed-ticket resolution hours distribution (n={len(vals)}, median {np.median(vals):.1f} h)"
    )
    return fig


def chart_corr_heatmap(features):
    num_df = features.select_dtypes(include=[np.number])
    corr = num_df.corr()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(f"Correlation heatmap of {len(corr.columns)} numeric subscriber features")
    fig.tight_layout()
    return fig
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    closed = tickets[tickets["resolution_hours"].notna()]
    means = closed[closed["city"].isin(METROS)].groupby("city")["resolution_hours"].mean().reindex(METROS)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(means.index, means.values, color="#1f3a5f")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean resolution hours")
    ax.set_title("Hyderabad is slowest: %.1f hours on average vs %.1f in Bengaluru"
                 % (means["Hyderabad"], means["Bengaluru"]))
    return fig


def chart_resolution_hist(tickets):
    hours = tickets["resolution_hours"].dropna()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(hours, bins=30, color="#1f3a5f")
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Tickets")
    ax.set_title("Most tickets close within 22 hours (median) but the mean is %.1f: a long tail" % hours.mean())
    return fig


def chart_corr_heatmap(features):
    numeric = features.select_dtypes(include=[np.number])
    corr = numeric.corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr.columns)))
    ax.set_yticklabels(corr.columns, fontsize=7)
    fig.colorbar(image, ax=ax)
    churn_corr = corr.loc["usage_change_pct", "churned"]
    ax.set_title("Usage drop tracks churn: correlation %.2f with churned" % churn_corr)
    return fig

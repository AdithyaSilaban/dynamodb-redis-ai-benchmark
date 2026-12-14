import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("results/charts", exist_ok=True)
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.8

NAVY = "#1B365D"
TEAL = "#0D9488"
LIGHT_BG = "#F8FAFC"


def plot_100k_charts():
    csv_path = "results/raw/benchmark_100k_per_run.csv"
    if not os.path.exists(csv_path):
        print(f"Lewati grafik 100K: {csv_path} belum ditemukan.")
        return

    df = pd.read_csv(csv_path)
    ops_order = ["Bulk Load (100K)", "Read by Key", "Query Filter & Agg", "Update"]
    ops_labels = ["Bulk Load\n(100K)", "Read by Key\n(2K)", "Query Filter\n& Agg (100)", "Update\n(1K)"]

    def get_metric(db, col):
        means, sds = [], []
        for op in ops_order:
            sub = df[(df["Database"] == db) & (df["Operasi"] == op)][col]
            means.append(float(sub.mean()))
            sds.append(float(sub.std(ddof=1)))
        return means, sds

    r_lat, r_lat_sd = get_metric("Redis", "Mean_ms")
    d_lat, d_lat_sd = get_metric("DynamoDB Local", "Mean_ms")
    r_tp, r_tp_sd = get_metric("Redis", "Throughput_ops")
    d_tp, d_tp_sd = get_metric("DynamoDB Local", "Throughput_ops")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)
    x = np.arange(len(ops_labels))
    w = 0.36

    b1 = ax1.bar(x - w / 2, r_lat, w, yerr=r_lat_sd, capsize=3, label="Redis 7 (In-Memory)", color=TEAL, zorder=3)
    b2 = ax1.bar(x + w / 2, d_lat, w, yerr=d_lat_sd, capsize=3, label="Amazon DynamoDB Local", color=NAVY, zorder=3)
    ax1.set_yscale("log")
    ax1.set_ylabel("Mean Latency (ms) — Log Scale", fontweight="bold")
    ax1.set_title("(a) Mean Operation Latency (Lower is Better)", fontweight="bold", color=NAVY)
    ax1.set_xticks(x)
    ax1.set_xticklabels(ops_labels, fontsize=9, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
    ax1.legend(facecolor=LIGHT_BG)
    for bar, val in zip(b1, r_lat):
        ax1.text(bar.get_x() + bar.get_width() / 2, val * 1.25, f"{val:.3f}" if val < 1 else f"{val:.2f}", ha="center", fontsize=8, fontweight="bold", color=TEAL)
    for bar, val in zip(b2, d_lat):
        ax1.text(bar.get_x() + bar.get_width() / 2, val * 1.25, f"{val:.2f}", ha="center", fontsize=8, fontweight="bold", color=NAVY)

    b3 = ax2.bar(x - w / 2, r_tp, w, yerr=r_tp_sd, capsize=3, label="Redis 7 (In-Memory)", color=TEAL, zorder=3)
    b4 = ax2.bar(x + w / 2, d_tp, w, yerr=d_tp_sd, capsize=3, label="Amazon DynamoDB Local", color=NAVY, zorder=3)
    ax2.set_yscale("log")
    ax2.set_ylabel("Throughput (ops/s) — Log Scale", fontweight="bold")
    ax2.set_title("(b) Operation Throughput (Higher is Better)", fontweight="bold", color=NAVY)
    ax2.set_xticks(x)
    ax2.set_xticklabels(ops_labels, fontsize=9, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
    ax2.legend(facecolor=LIGHT_BG)
    for bar, val in zip(b3, r_tp):
        ax2.text(bar.get_x() + bar.get_width() / 2, val * 1.3, f"{val:,.0f}" if val >= 100 else f"{val:.2f}", ha="center", fontsize=8, fontweight="bold", color=TEAL)
    for bar, val in zip(b4, d_tp):
        ax2.text(bar.get_x() + bar.get_width() / 2, val * 1.3, f"{val:.2f}", ha="center", fontsize=8, fontweight="bold", color=NAVY)

    plt.tight_layout(pad=1.6)
    plt.savefig("results/charts/chart_100k_latency_throughput.png", dpi=300)
    plt.close()
    print("Berhasil menyimpan: results/charts/chart_100k_latency_throughput.png")


if __name__ == "__main__":
    plot_100k_charts()

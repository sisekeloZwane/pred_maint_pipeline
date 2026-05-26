import json
import os
import sqlite3
import matplotlib.pyplot as plt
import pandas as pd
from src.storage.database import Database
from src.utils.config import CONFIG
from src.utils.logger import get_logger

logger    = get_logger(__name__)
OUT_DIR   = CONFIG["paths"]["outputs"]
COLORS    = {"ok": "#2196F3", "fail": "#F44336", "neutral": "#607D8B"}

plt.rcParams.update({
    "figure.figsize": (7, 4),
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


def _save(name):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.clf()
    logger.info(f"Saved: {path}")


def plot_failure_distribution(df):
    counts = df["machine_failure"].value_counts().sort_index()
    plt.bar(["No Failure", "Failure"], counts.values,
            color=[COLORS["ok"], COLORS["fail"]], width=0.4, edgecolor="white")
    for i, v in enumerate(counts.values):
        plt.text(i, v + 30, f"{v:,}\n({v/len(df):.1%})", ha="center", fontsize=9)
    plt.title("Failure Distribution")
    plt.ylabel("Count")
    _save("1_failure_distribution.png")


def plot_failure_by_type(df):
    if "type" not in df.columns:
        return
    rates = df.groupby("type")["machine_failure"].mean().reindex(["L", "M", "H"])
    bars  = plt.bar(["Low (L)", "Medium (M)", "High (H)"], rates.values * 100,
                    color=[COLORS["fail"], COLORS["neutral"], COLORS["ok"]],
                    width=0.4, edgecolor="white")
    for bar, val in zip(bars, rates.values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                 f"{val:.1%}", ha="center", fontsize=9)
    plt.title("Failure Rate by Machine Type")
    plt.ylabel("Failure Rate (%)")
    _save("2_failure_by_type.png")


def plot_sensor_distributions(df):
    sensors = [("torque_nm", "Torque (Nm)"), ("tool_wear_min", "Tool Wear (min)"),
               ("rot_speed_rpm", "Rotational Speed (rpm)"), ("temp_diff", "Temp Difference (K)")]
    sensors = [(c, l) for c, l in sensors if c in df.columns]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax, (col, label) in zip(axes.flatten(), sensors):
        ax.hist(df[df["machine_failure"]==0][col], bins=40, alpha=0.6,
                color=COLORS["ok"], label="No Failure", density=True)
        ax.hist(df[df["machine_failure"]==1][col], bins=40, alpha=0.7,
                color=COLORS["fail"], label="Failure", density=True)
        ax.set_title(label)
        ax.legend(fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.suptitle("Sensor Distributions: Failure vs No Failure", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "3_sensor_distributions.png"), dpi=120, bbox_inches="tight")
    plt.clf()
    logger.info("Saved : 3_sensor_distributions.png")


def plot_wear_vs_torque(df):
    ok   = df[df["machine_failure"] == 0]
    fail = df[df["machine_failure"] == 1]
    plt.scatter(ok["tool_wear_min"],   ok["torque_nm"],
                s=4, alpha=0.3, color=COLORS["ok"],   label="No Failure")
    plt.scatter(fail["tool_wear_min"], fail["torque_nm"],
                s=12, alpha=0.8, color=COLORS["fail"], label="Failure", zorder=3)
    plt.title("Tool Wear vs Torque")
    plt.xlabel("Tool Wear (min)")
    plt.ylabel("Torque (Nm)")
    plt.legend()
    _save("4_wear_vs_torque.png")


def plot_feature_importance():
    mpath = CONFIG["paths"]["metrics"]
    if not os.path.exists(mpath):
        logger.warning("metrics.json not found — run model stage first")
        return
    with open(mpath) as f:
        metrics = json.load(f)
    series = pd.Series(metrics.get("feature_importances", {})).nlargest(10).sort_values()
    colors = [COLORS["fail"] if v == series.max() else COLORS["neutral"] for v in series]
    series.plot(kind="barh", color=colors, edgecolor="white")
    plt.title("Top 10 Feature Importances")
    plt.xlabel("Importance Score")
    _save("5_feature_importance.png")


def plot_failure_modes(df):
    modes = {"twf": "Tool Wear", "hdf": "Heat Dissipation",
             "pwf": "Power", "osf": "Overstrain", "rnf": "Random"}
    present = {lbl: df[col].sum() for col, lbl in modes.items() if col in df.columns}
    if not present:
        return
    pd.Series(present).sort_values().plot(kind="barh", color=COLORS["fail"], edgecolor="white")
    plt.title("Failure Cases by Mode")
    plt.xlabel("Number of Failures")
    _save("6_failure_modes.png")


def run():
    #logger.info("=" * 50)
    logger.info("STAGE 5: VISUALS")
    #logger.info("=" * 50)
    os.makedirs(OUT_DIR, exist_ok=True)

    df = Database().read_clean()
    logger.info(f"Loaded {len(df):,} rows from database")

    plot_failure_distribution(df)
    plot_failure_by_type(df)
    plot_sensor_distributions(df)
    plot_wear_vs_torque(df)
    plot_feature_importance()
    plot_failure_modes(df)

    logger.info(f"Visualizations saved to: {OUT_DIR}")


if __name__ == "__main__":
    run()

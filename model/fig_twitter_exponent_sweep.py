"""Plot the completed Twitter gain-by-loss audience-incentive sweep.

Input is summary.csv from epistemic_inequality_experiments.py. The figure
shows four distinct outcomes: degree/fake-share association, trust
multimodality, trust calibration, and model welfare. Each cell is annotated
with its across-replicate mean and 95% Student-t confidence half-width.

Usage:
    python fig_twitter_exponent_sweep.py data/epistemic_inequality_twitter/summary.csv \\
        figures/paper_v3/fig_twitter_exponent_sweep.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import figstyle as fs

fs.setup()

CM_RHO = LinearSegmentedColormap.from_list(
    "rho_diverging",
    ["#2166ac", "#f7f7f5", "#d6604d"],
)

PANELS = [
    dict(
        mean="rho_deg_fakeshare_mean",
        ci="rho_deg_fakeshare_ci95_halfwidth",
        title="audience and fake-sharing association",
        subtitle="Spearman correlation (agents sharing >=5 items)",
        cmap=CM_RHO, vmin=-0.8, vmax=0.8, fmt=".2f", letter="A",
        center=0.0, scale=1.0,
    ),
    dict(
        mean="dip4_mean",
        ci="dip4_ci95_halfwidth",
        title="trust multimodality",
        subtitle="Hartigan's dip statistic",
        cmap=fs.CM_SPLIT, vmin=0.0, vmax=0.22, fmt=".3f", letter="B",
        center=None, scale=4.0,
    ),
    dict(
        mean="trust_mse_mean",
        ci="trust_mse_ci95_halfwidth",
        title="trust calibration error",
        subtitle="mean squared error relative to true checker quality",
        cmap=fs.CM_LOCK, vmin=0.0, vmax=0.10, fmt=".3f", letter="C",
        center=None, scale=1.0,
    ),
    dict(
        mean="welfare_sen_mean",
        ci="welfare_sen_ci95_halfwidth",
        title="model welfare",
        subtitle="Sen index (normalized payoff × (1 − Gini))",
        cmap=fs.CM_GAP, vmin=0.0, vmax=0.9, fmt=".2f", letter="D",
        center=None, scale=1.0,
    ),
]


def _relative_luminance(rgb):
    rgb = np.asarray(rgb[:3], dtype=float)
    linear = np.where(
        rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4
    )
    return float(np.dot(linear, [0.2126, 0.7152, 0.0722]))


def make(summary_csv, out_path):
    data = pd.read_csv(summary_csv)
    required = {
        "gamma_gain", "gamma_loss",
        *(p["mean"] for p in PANELS),
        *(p["ci"] for p in PANELS),
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"summary CSV missing columns: {sorted(missing)}")

    gains = np.sort(data.gamma_gain.unique())
    losses = np.sort(data.gamma_loss.unique())
    if len(data) != 16 or len(gains) != 4 or len(losses) != 4:
        raise ValueError("expected a complete 4 x 4 gain/loss exponent grid")
    if data.groupby(["gamma_gain", "gamma_loss"]).size().ne(1).any():
        raise ValueError("duplicate exponent-pair rows in summary CSV")

    baseline_i = int(np.flatnonzero(np.isclose(gains, 1.0))[0])
    baseline_j = int(np.flatnonzero(np.isclose(losses, 1.0))[0])
    constant_penalty_i = baseline_i
    constant_penalty_j = int(np.flatnonzero(np.isclose(losses, 0.0))[0])

    fig, axes = plt.subplots(2, 2, figsize=(fs.W2, 9.8 * fs.CM))
    fig.subplots_adjust(
        left=0.085, right=0.965, top=0.91, bottom=0.18,
        hspace=0.48, wspace=0.46,
    )

    for ax, panel in zip(axes.flat, PANELS):
        mean = (
            data.pivot(index="gamma_gain", columns="gamma_loss", values=panel["mean"])
            .reindex(index=gains, columns=losses)
            .to_numpy(dtype=float)
        )
        hw = (
            data.pivot(index="gamma_gain", columns="gamma_loss", values=panel["ci"])
            .reindex(index=gains, columns=losses)
            .to_numpy(dtype=float)
        )
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(hw)):
            raise ValueError(f"non-finite mean or CI in {panel['title']}")

        if panel["scale"] != 1.0:
            mean = mean / panel["scale"]
            hw = hw / panel["scale"]

        image = ax.imshow(
            mean,
            origin="lower",
            interpolation="nearest",
            cmap=panel["cmap"],
            vmin=panel["vmin"],
            vmax=panel["vmax"],
            aspect="equal",
        )
        ax.set_xticks(np.arange(len(losses)))
        ax.set_xticklabels([f"{x:g}" for x in losses])
        ax.set_yticks(np.arange(len(gains)))
        ax.set_yticklabels([f"{x:g}" for x in gains])
        ax.set_xlabel(r"loss-stake exponent $\gamma_\ell$")
        ax.set_ylabel(r"gain-stake exponent $\gamma_g$")
        ax.set_title(panel["title"], fontsize=7.5, pad=4)
        ax.text(
            0.5, 1.015, panel["subtitle"],
            transform=ax.transAxes, ha="center", va="bottom",
            fontsize=5.7, color=fs.INK2,
        )
        fs.panel_label(ax, panel["letter"], x=-0.13, y=1.025)
        ax.tick_params(axis="both", length=0, pad=2)

        for i in range(len(gains)):
            for j in range(len(losses)):
                rgba = panel["cmap"](
                    (mean[i, j] - panel["vmin"])
                    / (panel["vmax"] - panel["vmin"])
                )
                color = "white" if _relative_luminance(rgba) < 0.46 else fs.INK
                ax.text(
                    j, i,
                    f"{mean[i, j]:{panel['fmt']}}\n±{hw[i, j]:{panel['fmt']}}",
                    ha="center", va="center", color=color, fontsize=5.7,
                    linespacing=1.25,
                )

        # Published linear/linear baseline: solid outline.
        ax.add_patch(Rectangle(
            (baseline_j - 0.48, baseline_i - 0.48),
            0.96, 0.96, fill=False, edgecolor="black",
            linewidth=1.05, linestyle="-",
        ))
        # Constant penalty with linear gain: dashed outline.
        ax.add_patch(Rectangle(
            (constant_penalty_j - 0.48, constant_penalty_i - 0.48),
            0.96, 0.96, fill=False, edgecolor="white",
            linewidth=1.15, linestyle="--",
        ))
        for spine in ax.spines.values():
            spine.set_linewidth(0.55)

        colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.035)
        if panel["mean"] == "rho_deg_fakeshare_mean":
            colorbar.set_ticks([-0.8, -0.4, 0, 0.4, 0.8])
        elif panel["mean"] == "dip4_mean":
            colorbar.set_ticks([0.0, 0.05, 0.10, 0.15, 0.20])
        elif panel["mean"] == "trust_mse_mean":
            colorbar.set_ticks([0.0, 0.025, 0.05, 0.075, 0.10])
        else:
            colorbar.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8])
        colorbar.ax.tick_params(labelsize=5.5, length=2)

    legend_handles = [
        Line2D(
            [], [], color="black", linewidth=1.05, linestyle="-",
            label="published baseline: (1, 1)",
        ),
        Line2D(
            [], [], color=fs.INK2, linewidth=1.15, linestyle="--",
            label="constant penalty: (1, 0)",
        ),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center",
        bbox_to_anchor=(0.5, 0.095), ncol=2,
        frameon=False, fontsize=6.0,
    )
    fig.text(
        0.5, 0.035,
        "Cells show mean ± 95% Student-t confidence half-width across 10 runs. "
        "The dip panel reports the unscaled Hartigan dip (dip4 / 4). "
        "Higher values are better for welfare; lower values are better for trust MSE.",
        ha="center", va="bottom", fontsize=5.6, color=fs.INK2,
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    print(f"saved {out_path.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary_csv", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    make(args.summary_csv, args.out)


if __name__ == "__main__":
    main()

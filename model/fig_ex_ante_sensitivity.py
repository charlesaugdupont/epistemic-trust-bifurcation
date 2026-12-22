"""Plot ex-ante group shares across gain/loss audience exponents.

Input is the CSV written by ex_ante_sensitivity.py. This figure is a
deterministic threshold calculation on the observed degree sequence, not a
simulation outcome.

Usage:
    python model/fig_ex_ante_sensitivity.py \\
        data/ex_ante_exponent_sensitivity.csv \\
        figures/paper_v3/fig_ex_ante_sensitivity.png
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
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import figstyle as fs

fs.setup()

PANELS = [
    (
        "priced_out_and_initially_inactive_share",
        "economically priced out",
        fs.CM_LOCK,
        "A",
    ),
    (
        "viable_but_initially_inactive_share",
        "viable but initially inactive",
        fs.CM_TRAP,
        "B",
    ),
    (
        "initially_eligible_and_viable_share",
        "initially eligible",
        fs.CM_GEN,
        "C",
    ),
]


def make(csv_path, out_path):
    data = pd.read_csv(csv_path)
    required = {
        "gamma_gain", "gamma_loss",
        *(item[0] for item in PANELS),
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    gains = np.sort(data.gamma_gain.unique())
    losses = np.sort(data.gamma_loss.unique())
    if len(gains) != 4 or len(losses) != 4 or len(data) != 16:
        raise ValueError("expected a complete 4 x 4 gain/loss exponent grid")

    fig, axes = plt.subplots(1, 3, figsize=(fs.W2, 3.25))
    ims = []
    baseline_i = int(np.where(np.isclose(gains, 1.0))[0][0])
    baseline_j = int(np.where(np.isclose(losses, 1.0))[0][0])

    for ax, (column, title, cmap, letter) in zip(axes, PANELS):
        table = (
            data.pivot(index="gamma_gain", columns="gamma_loss", values=column)
            .reindex(index=gains, columns=losses)
        )
        values = table.to_numpy(dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"incomplete values for {column}")
        im = ax.imshow(
            values,
            origin="lower",
            vmin=0.0,
            vmax=1.0,
            cmap=cmap,
            interpolation="nearest",
            aspect="equal",
        )
        ims.append(im)
        ax.set_xticks(np.arange(len(losses)))
        ax.set_xticklabels([f"{x:g}" for x in losses])
        ax.set_yticks(np.arange(len(gains)))
        ax.set_yticklabels([f"{x:g}" for x in gains])
        ax.set_xlabel(r"loss-stake exponent $\gamma_\ell$")
        ax.set_title(title, fontsize=7.1, pad=5)
        ax.set_ylabel(r"gain-stake exponent $\gamma_g$")
        fs.panel_label(ax, letter, x=-0.16, y=1.02)

        for i in range(len(gains)):
            for j in range(len(losses)):
                value = values[i, j]
                color = "white" if value >= 0.48 else fs.INK
                ax.text(
                    j, i, f"{100 * value:.1f}",
                    ha="center", va="center", color=color, fontsize=6.0,
                )

        # The published baseline is gamma_gain = gamma_loss = 1.
        ax.add_patch(Rectangle(
            (baseline_j - 0.48, baseline_i - 0.48),
            0.96, 0.96, fill=False, edgecolor="white", linewidth=1.1,
        ))
        ax.tick_params(axis="both", length=0, pad=2)
        for spine in ax.spines.values():
            spine.set_linewidth(0.55)

        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.035)
        cb.set_ticks([0.0, 0.5, 1.0])
        cb.set_ticklabels(["0", "50", "100"])
        cb.ax.tick_params(labelsize=5.5, length=2)
        cb.set_label("population (%)", fontsize=5.8, labelpad=3)

    fig.text(
        0.5, 0.015,
        "Deterministic degree-sequence classification; white outline marks the published "
        r"linear/linear baseline ($\gamma_g=\gamma_\ell=1$).",
        ha="center", va="bottom", fontsize=6.0, color=fs.INK2,
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.84, bottom=0.20, wspace=0.60)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    print(f"saved {out_path.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    make(args.csv, args.out)


if __name__ == "__main__":
    main()

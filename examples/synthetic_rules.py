"""Generate a dataset-free illustration of Neurocore's actual local update rules."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core import Cortex, present


def run_presentation(c, raster, learn_e):
    p = c.p
    return present(
        raster, c.We, c.theta, c.Wo, c.theta_o, np.zeros((1, 1)),
        learn_e, False, 0.0,
        p["beta_e"], p["th_e"], p["ref_e"], p["theta_plus"], p["w_ei"],
        p["th_i"], p["w_ie"], p["v_floor"], p["tau_pre"], p["tau_post"],
        p["nu_pre"], p["nu_post"], p["w_max"], p["beta_o"], p["th_o"],
        p["w_oo"], p["a_plus_o"], p["a_minus_o"], p["theta_plus_o"],
    )[0]


def timing_curve():
    records = []
    for lag in range(-25, 26):
        # Positive lag means the probe arrives before the postsynaptic trigger.
        c = Cortex(n_in=2, n_exc=1, n_out=1, T=80, seed=0,
                   th_e=1.0, theta_plus=0.0, nu_pre=0.01)
        c.We[:] = np.array([[1.05], [0.1]])
        raster = np.zeros((80, 2), np.uint8)
        raster[40, 0] = 1
        raster[40 - lag, 1] = 1
        counts = run_presentation(c, raster, True)
        assert counts[0] == 1
        records.append((lag, float(c.We[1, 0] - 0.1)))
    return records


def inhibition_curve():
    records = []
    for strength in (0, 10, 20, 30, 40):
        for seed in range(6):
            raster = (np.random.default_rng(seed).random((150, 784)) < 0.05).astype(np.uint8)
            c = Cortex(n_exc=50, seed=0, w_ie=float(strength))
            counts = run_presentation(c, raster, False)
            records.append((strength, seed, int((counts > 0).sum())))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("docs"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    timing = timing_curve()
    inhibition = inhibition_curve()
    for name, headers, rows in (
        ("synthetic_stdp.csv", ("post_minus_probe_ms", "delta_weight"), timing),
        ("synthetic_inhibition.csv", ("inhibition_strength", "raster_seed", "active_neurons"), inhibition),
    ):
        with (args.out / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(headers)
            writer.writerows(rows)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.6))
    fig.patch.set_facecolor("#111827")
    for ax in axes:
        ax.set_facecolor("#192434")
        ax.tick_params(colors="#b6c2d1")
        ax.xaxis.label.set_color("#e5eaf0")
        ax.yaxis.label.set_color("#e5eaf0")
        ax.spines[["left", "bottom"]].set_color("#9aabba")
        ax.grid(alpha=0.13, color="white")
    x, y = np.asarray(timing).T
    ax = axes[0]
    ax.scatter(x[x < 0], y[x < 0], color="#ef9c8f", s=22, zorder=3)
    ax.scatter(x[x >= 0], y[x >= 0], color="#76dbbf", s=22, zorder=3)
    ax.axhline(0, color="#b6c2d1", linewidth=1)
    ax.axvline(0, color="#b6c2d1", linewidth=1, linestyle=":")
    ax.set(title="A   Spike timing changes weight", xlabel="Post − probe spike time (ms)",
           ylabel="Change in probe synaptic weight")
    ax.title.set_color("#e5eaf0")
    ax.text(0.04, 0.95, "Probe after post", transform=ax.transAxes,
            color="#ef9c8f", va="top", fontsize=10)
    ax.text(0.96, 0.95, "Probe before post", transform=ax.transAxes,
            color="#76dbbf", va="top", ha="right", fontsize=10)
    ax = axes[1]
    values = np.asarray(inhibition)
    for j, strength in enumerate((0, 10, 20, 30, 40)):
        observed = values[values[:, 0] == strength, 2]
        ax.scatter(np.full(6, strength) + np.linspace(-0.9, 0.9, 6), observed,
                   s=26, alpha=0.9, color="#76dbbf", zorder=3)
        ax.plot(strength, observed.mean(), marker="_", markersize=28,
                color="#ffbf44", linewidth=0, markeredgewidth=3, zorder=4)
    ax.set(title="B   Inhibition alters active neurons", xlabel="Lateral inhibition strength",
           ylabel="Active excitatory neurons (out of 50)", xticks=[0, 10, 20, 30, 40],
           ylim=(-2, 53))
    ax.title.set_color("#e5eaf0")
    fig.text(0.055, 0.94, "NEUROCORE  /  LOCAL LEARNING RULES", color="#ffbf44",
             fontsize=19, weight="bold")
    fig.text(0.055, 0.895, "Actual synthetic-input experiments • no dataset or checkpoint used",
             color="#e5eaf0", fontsize=13)
    fig.text(0.055, 0.075, "A  One trigger, one probe; fixed initial probe weight 0.10; nu_pre=0.01.", color="#a9b9cb", fontsize=10)
    fig.text(0.055, 0.041, "B  150 ms × 784 inputs; 5% spike probability; fixed network seed 0; gold marks the arithmetic mean.",
             color="#a9b9cb", fontsize=10)
    fig.subplots_adjust(left=0.075, right=0.965, top=0.79, bottom=0.18, wspace=0.33)
    fig.savefig(args.out / "synthetic-learning-rules.png", dpi=160, facecolor=fig.get_facecolor())
    print("STDP extrema:", min(y), max(y))
    print("Mean active neurons by strength:", {s: float(values[values[:,0] == s, 2].mean()) for s in (0,10,20,30,40)})


if __name__ == "__main__":
    main()

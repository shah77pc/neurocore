"""Check trace-decay STDP against the implemented analytic pair-update equations."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

from core import Cortex
from examples.synthetic_rules import run_presentation


WEIGHTS = (0.05, 0.25, 0.50, 0.80)
TAUS_MS = (5.0, 10.0, 20.0)
DEPRESSION_RATES = (0.0001, 0.01)
LAGS_MS = (1, 2, 5, 10, 20, 40, 45, 46, 47, 60, 80, 90, 92, 93, 100, 120)


def expected_delta(weight, lag, tau, depression_rate, potentiation_rate=0.03):
    if lag == 0:
        return 0.0
    trace = math.exp(-abs(lag) / tau)
    if trace <= 1e-4:
        return 0.0
    if lag > 0:  # pre before post: increase by a fraction of remaining headroom.
        return potentiation_rate * trace * (1.0 - weight)
    return -depression_rate * trace * weight


def run_cases():
    rows = []
    for weight in WEIGHTS:
        for tau in TAUS_MS:
            for depression_rate in DEPRESSION_RATES:
                for lag in (-np.asarray(LAGS_MS)).tolist() + [0] + list(LAGS_MS):
                    c = Cortex(n_in=2, n_exc=1, n_out=1, T=250, seed=0,
                               th_e=1.0, theta_plus=0.0, nu_pre=depression_rate,
                               tau_pre=tau, tau_post=tau)
                    c.We[:] = np.array([[1.05], [weight]])
                    raster = np.zeros((250, 2), dtype=np.uint8)
                    raster[125, 0] = 1
                    raster[125 - lag, 1] = 1
                    counts = run_presentation(c, raster, True)
                    assert counts[0] == 1, "Probe/trigger produced an invalid single-spike trial"
                    delta = float(c.We[1, 0] - weight)
                    expected = expected_delta(weight, lag, tau, depression_rate)
                    error = abs(delta - expected)
                    assert error <= 1e-12, (weight, tau, depression_rate, lag, delta, expected)
                    assert 0.0 <= c.We[1, 0] <= 1.0
                    rows.append((weight, tau, depression_rate, lag,
                                 delta, expected, error))
    return rows


def draw_plot(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    fig.patch.set_facecolor("#111827")
    colors = ("#76dbbf", "#ffbf44", "#a0b7ef")
    arr = np.asarray(rows)
    for ax, direction, title in zip(
        axes, (1, -1), ("A   Potentiation: remaining headroom", "B   Depression: existing weight")
    ):
        ax.set_facecolor("#192434")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#94a3b8")
        ax.tick_params(colors="#b6c2d1")
        ax.set_yscale("symlog", linthresh=1e-4, linscale=0.5)
        ax.set_ylim(-0.00001, 1.5)
        ax.set_xlim(0, 122)
        ax.grid(alpha=0.13, color="white")
        ax.axhline(0.0, color="#94a3b8", linewidth=1)
        for tau, color in zip(TAUS_MS, colors):
            selected = arr[(arr[:,1] == tau) & (arr[:,3] * direction > 0)]
            distances = np.abs(selected[:,3])
            normalization = 0.03 * (1.0-selected[:,0]) if direction > 0 else selected[:,2]*selected[:,0]
            normalized = np.abs(selected[:,4]) / normalization
            ax.scatter(distances, normalized, s=15, color=color, alpha=0.70, linewidth=0)
            dt = np.arange(1, 121)
            expected = np.exp(-dt / tau)
            expected[expected <= 1e-4] = 0.0
            ax.plot(dt, expected, color=color, linewidth=1, alpha=0.65, label=f"τ = {tau:.0f} ms")
        ax.set_title(title, color="#e5eaf0", loc="left", fontsize=13)
        ax.set_xlabel("Probe–post separation |Δt| (ms)", color="#e5eaf0")
        ax.set_ylabel("Normalized |Δw| (trace fraction)", color="#e5eaf0")
        ax.legend(facecolor="#192434", edgecolor="none", labelcolor="#e5eaf0")
    fig.text(0.06, 0.94, "NEUROCORE  /  STDP TRACE ROBUSTNESS", color="#ffbf44",
             fontsize=19, weight="bold")
    fig.text(0.06, 0.887, f"{len(rows)} isolated spike-pair trials • measured points vs analytic decay",
             color="#e5eaf0", fontsize=13)
    fig.text(0.06, 0.065,
             "4 starting weights × 3 trace constants × 2 depression rates. All values from the actual model.",
             color="#a9b9cb", fontsize=10)
    fig.text(0.06, 0.035, "Trace ≤ 10⁻⁴ is truncated to zero. Overlapping points agree after normalization; simultaneous pairs omitted from plot.",
             color="#a9b9cb", fontsize=10)
    fig.subplots_adjust(left=0.09, right=0.96, top=0.79, bottom=0.19, wspace=0.29)
    fig.savefig(output, dpi=160, facecolor=fig.get_facecolor())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=Path("docs"), type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = run_cases()
    with (args.out / "stdp_robustness.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("initial_probe_weight", "tau_ms", "nu_pre", "post_minus_probe_ms",
                         "measured_delta", "expected_delta", "absolute_error"))
        writer.writerows(rows)
    draw_plot(rows, args.out / "stdp-robustness.png")
    print(f"{len(rows)} cases, maximum absolute error {max(row[-1] for row in rows):.3e}")
    print("Positive, negative, exact-zero expected updates:",
          sum(row[-2] > 0 for row in rows), sum(row[-2] < 0 for row in rows),
          sum(row[-2] == 0 for row in rows))


if __name__ == "__main__":
    main()

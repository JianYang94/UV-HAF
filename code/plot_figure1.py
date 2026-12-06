"""Figure 1 v4: ozone--UV divergence and pathway-dependent radiative controls."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


SCENARIOS = ("ssp126", "ssp245", "ssp585")
LABELS = {"ssp126": "SSP1-2.6", "ssp245": "SSP2-4.5", "ssp585": "SSP5-8.5"}
COLORS = {"ssp126": "#0072B2", "ssp245": "#E69F00", "ssp585": "#CC79A7"}
FACTORS = ("ozone", "cloud", "aerosol")
FACTOR_LABELS = {"ozone": "Ozone", "cloud": "Cloud", "aerosol": "Aerosol"}
FACTOR_COLORS = {"ozone": "#7B3294", "cloud": "#008837", "aerosol": "#E66101"}


def smooth11(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, float)
    return np.convolve(np.pad(values, (5, 5), mode="edge"),
                       np.ones(11) / 11, mode="valid")


def load_trajectories(path: Path) -> dict[str, dict[str, np.ndarray]]:
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    out = {}
    for scenario in SCENARIOS:
        subset = sorted((row for row in rows if row["scenario"] == scenario),
                        key=lambda row: int(row["year"]))
        out[scenario] = {
            "year": np.array([int(row["year"]) for row in subset]),
            "ozone": smooth11(np.array([float(row["ozone_change_pct"]) for row in subset])),
            "uv": smooth11(np.array([float(row["uv_change_pct"]) for row in subset])),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path,
                        default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.repo_root.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    trajectories = load_trajectories(
        root / "data" / "derived" / "Figure2_source_data.csv"
    )
    driver_data = np.load(
        root / "data" / "derived" / "Extended_Data_Figure_3_source_fields_0p5deg.npz"
    )
    driver_years = np.asarray(driver_data["time_years"], float)
    period_masks = {
        "mid": (driver_years >= 2041) & (driver_years <= 2060),
        "late": (driver_years >= 2081) & (driver_years <= 2100),
    }
    driver_means = {
        (period, scenario, factor): float(np.nanmean(
            np.asarray(driver_data[f"series_{scenario}_{factor}"], float)[mask]
        ))
        for period, mask in period_masks.items()
        for scenario in SCENARIOS
        for factor in FACTORS
    }

    matplotlib.rcParams.update({
        "font.family": "Arial", "font.size": 6.4, "axes.labelsize": 8.2,
        "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
        "legend.fontsize": 6.7, "axes.linewidth": 0.65,
        "xtick.major.width": 0.65, "ytick.major.width": 0.65,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    fig, axs = plt.subplots(2, 2, figsize=(7.205, 4.82))
    fig.subplots_adjust(left=0.095, right=0.985, top=0.925, bottom=0.105,
                        wspace=0.25, hspace=0.29)
    # Column-wise reading order: a,b on the left and c,d on the right.
    axa, axc, axb, axd = axs.flat

    for ax in axs.flat:
        ax.tick_params(direction="out", top=True, right=True)
        for spine in ax.spines.values():
            spine.set_visible(True)

    phases = (
        (2015, 2025, "Reference period", "#E4E4E4"),
        (2041, 2060, "Mid-century", "#EAF1F4"),
        (2081, 2100, "Late-century", "#F6E9EC"),
    )
    for ax in (axa, axb):
        for x0, x1, _, color in phases:
            ax.axvspan(x0, x1, color=color, lw=0, zorder=0)
            ax.axvline(x0, color="#B0B0B0", lw=0.45,
                       ls=(0, (2, 2)), zorder=1)
            ax.axvline(x1, color="#B0B0B0", lw=0.45,
                       ls=(0, (2, 2)), zorder=1)
        ax.axhline(0, color="#777777", lw=0.55, zorder=1)
        ax.set_xlim(2015, 2100)
        ax.set_xticks((2020, 2040, 2060, 2080, 2100))
        trans = ax.get_xaxis_transform()
        for x0, x1, label, _ in phases:
            ax.text((x0 + x1) / 2, 1.025, label, transform=trans,
                    ha="center", va="bottom", fontsize=6.3,
                    clip_on=False)

    scenario_handles = [
        Line2D([0], [0], color=COLORS[s], lw=1.45, label=LABELS[s])
        for s in SCENARIOS
    ]
    for scenario in SCENARIOS:
        item = trajectories[scenario]
        axa.plot(item["year"], item["ozone"], color=COLORS[scenario], lw=1.45)
        axb.plot(item["year"], item["uv"], color=COLORS[scenario], lw=1.45)

    axa.set_ylim(-0.65, 5.85)
    axb.set_ylim(-1.30, 11.15)
    axa.set_ylabel("Estimated total-column ozone change (%)")
    axb.set_ylabel("Erythemal UV dose change (%)")
    axa.set_xlabel("Year", labelpad=2)
    axb.set_xlabel("Year")

    for ax in (axa, axb):
        ax.legend(handles=scenario_handles, frameon=False,
                  ncol=3, loc="upper left", bbox_to_anchor=(0.065, 0.988),
                  borderaxespad=0,
                  borderpad=0.0, handlelength=1.45, columnspacing=0.75,
                  handletextpad=0.45)

    # Period-specific descriptions follow the established Figure 2 style.
    a_mid_note = axa.text(2050.5, 0.70, "Ozone increases\noverall",
             transform=axa.get_xaxis_transform(), ha="center", va="center",
             fontsize=6.2, linespacing=1.05)
    axa.text(2090.5, 0.84, "Ozone remains\nelevated while\nUV rises",
             transform=axa.get_xaxis_transform(), ha="center", va="center",
             fontsize=6.2, linespacing=1.05)
    axb.text(2050.5, 0.58, "UV trajectories\ndiverge from\nozone",
             transform=axb.get_xaxis_transform(), ha="center", va="center",
             fontsize=6.2, linespacing=1.05)
    axb.text(2090.5, 0.78, "Largest UV\nincrease under\nSSP5-8.5",
             transform=axb.get_xaxis_transform(), ha="center", va="center",
             fontsize=6.2, linespacing=1.05)

    # c: retain the original Extended Data Figure 1a trajectory presentation.
    for scenario in SCENARIOS:
        item = trajectories[scenario]
        axc.plot(item["ozone"], item["uv"], color=COLORS[scenario],
                 lw=1.45, label=LABELS[scenario])
        for year in (2050, 2100):
            idx = int(np.where(item["year"] == year)[0][0])
            axc.scatter(item["ozone"][idx], item["uv"][idx], s=18,
                        facecolor=("white" if year == 2050 else COLORS[scenario]),
                        edgecolor=COLORS[scenario], linewidth=0.75, zorder=4)
        i0, i1 = 54, 59
        axc.annotate("", xy=(item["ozone"][i1], item["uv"][i1]),
                     xytext=(item["ozone"][i0], item["uv"][i0]),
                     arrowprops=dict(arrowstyle="->", color=COLORS[scenario],
                                     lw=0.85, mutation_scale=7))
    axc.axhline(0, color="#888888", lw=0.55)
    axc.axvline(0, color="#888888", lw=0.55)
    axc.set_xlabel("Estimated total-column ozone change (%)")
    axc.set_ylabel("Erythemal UV dose change (%)")
    c_handles = scenario_handles + [
        Line2D([0], [0], marker="o", color="none", lw=0,
               markerfacecolor="white", markeredgecolor="#666666",
               markersize=4.2, label="2050"),
        Line2D([0], [0], marker="o", color="none", lw=0,
               markerfacecolor="#666666", markeredgecolor="#666666",
               markersize=4.2, label="2100"),
    ]
    axc.legend(handles=c_handles, frameon=False, ncol=2,
               loc="upper left", bbox_to_anchor=(0.205, 0.965),
               borderpad=0.0,
               handlelength=1.65, columnspacing=0.75, handletextpad=0.4)
    axc.text(2.15, -0.78, "Ozone alone does not determine surface UV",
             ha="center", va="center", fontsize=6.2, linespacing=1.05)

    # d: paired period means. Open markers are mid-century; filled markers are late-century.
    x = np.arange(len(SCENARIOS), dtype=float)
    offsets = {"ozone": -0.20, "cloud": 0.0, "aerosol": 0.20}
    for scenario_index, scenario in enumerate(SCENARIOS):
        for factor in FACTORS:
            xpos = x[scenario_index] + offsets[factor]
            mid = driver_means[("mid", scenario, factor)]
            late = driver_means[("late", scenario, factor)]
            axd.plot([xpos, xpos], [mid, late], color=FACTOR_COLORS[factor],
                     lw=1.0, alpha=0.72, zorder=1)
            axd.plot(xpos, mid, marker="o", linestyle="none", markersize=5.8,
                     markerfacecolor="white", markeredgecolor=FACTOR_COLORS[factor],
                     markeredgewidth=0.95, zorder=3)
            axd.plot(xpos, late, marker="o", linestyle="none", markersize=5.8,
                     markerfacecolor=FACTOR_COLORS[factor],
                     markeredgecolor=FACTOR_COLORS[factor],
                     markeredgewidth=0.95, zorder=4)
    axd.axhline(0, color="#777777", lw=0.55)
    axd.set_xticks(x, [LABELS[s] for s in SCENARIOS])
    axd.set_ylabel("Mean contribution to CHS")
    axd.set_ylim(-0.34, 1.00)
    axd.text(1.58, 0.62, "Cloud strengthens",
             ha="center", va="center", fontsize=6.2)
    axd.text(1.10, -0.235, "Ozone changes sign in\nSSP2-4.5/SSP5-8.5",
             ha="center", va="center", fontsize=6.2, linespacing=1.05)
    factor_handles = [
        Line2D([0], [0], marker="o", color=FACTOR_COLORS[f], lw=1.2,
               markerfacecolor=FACTOR_COLORS[f],
               markeredgecolor=FACTOR_COLORS[f],
               markersize=5.8, label=FACTOR_LABELS[f]) for f in FACTORS
    ]
    period_handles = [
        Line2D([0], [0], marker="o", color="#555555", lw=0,
               markerfacecolor="white", markeredgecolor="#555555",
               markersize=5.8, label="Mid-century"),
        Line2D([0], [0], marker="o", color="#555555", lw=0,
               markerfacecolor="#555555", markeredgecolor="#555555",
               markersize=5.8, label="Late-century"),
    ]
    merged_handles = factor_handles + period_handles
    axd.legend(handles=merged_handles, frameon=False,
               ncol=2, loc="upper left",
               bbox_to_anchor=(0.065, 0.988),
               borderpad=0.0, handlelength=1.65,
               columnspacing=0.75, handletextpad=0.4)

    for letter, ax in (("a", axa), ("b", axb), ("c", axc), ("d", axd)):
        ax.text(0.020, 0.960, letter, transform=ax.transAxes,
                fontsize=10.5, fontweight="bold", va="top")

    stem = "Figure1"
    png = output / f"{stem}.png"
    pdf = output / f"{stem}.pdf"
    fig.savefig(png, dpi=600, facecolor="white",
                bbox_inches="tight", pad_inches=0.035)
    fig.savefig(pdf, facecolor="white",
                bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)

    table = output / "figure1_radiative_control_period_means_v4.csv"
    with table.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("period", "scenario", "factor", "mean_contribution_to_chs"))
        for period in ("mid", "late"):
            for scenario in SCENARIOS:
                for factor in FACTORS:
                    writer.writerow((period, scenario, factor,
                                     driver_means[(period, scenario, factor)]))
    print(png)
    print(pdf)
    print(table)


if __name__ == "__main__":
    main()

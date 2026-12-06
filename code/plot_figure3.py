"""Figure 3 v4: direct-UV effect on HAF and structural robustness."""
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


def smooth11(values: np.ndarray) -> np.ndarray:
    return np.convolve(np.pad(values, (5, 5), mode="edge"), np.ones(11) / 11, mode="valid")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root, output = args.repo_root.resolve(), args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    time_rows = list(csv.DictReader(
        (root / "data" / "derived" / "Figure2_source_data.csv").open(encoding="utf-8-sig")
    ))
    sensitivity_rows = list(csv.DictReader(
        (root / "data" / "derived" / "Extended_Data_Figure_1_source_data.csv").open(encoding="utf-8-sig")
    ))

    matplotlib.rcParams.update({
        "font.family": "Arial", "font.size": 6.4, "axes.labelsize": 8.2,
        "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
        "legend.fontsize": 6.7, "axes.linewidth": 0.65,
        "xtick.major.width": 0.65, "ytick.major.width": 0.65,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.205, 4.82))
    fig.subplots_adjust(left=0.095, right=0.985, top=0.925, bottom=0.105,
                        wspace=0.25, hspace=0.29)
    # Column-wise reading order: a,b on the left and c,d on the right.
    axa, axc, axb, axd = axes.flat

    for ax in axes.flat:
        ax.tick_params(direction="out", top=True, right=True)
        for spine in ax.spines.values():
            spine.set_visible(True)

    haf_series = {}
    for scenario in SCENARIOS:
        rows = sorted((row for row in time_rows if row["scenario"] == scenario),
                      key=lambda row: int(row["year"]))
        years = np.array([int(row["year"]) for row in rows])
        with_uv = smooth11(np.array([float(row["haf_with_uv"]) for row in rows]))
        without_uv = smooth11(np.array([float(row["haf_without_uv"]) for row in rows]))
        haf_series[scenario] = (years, with_uv, without_uv)
        axa.plot(years, with_uv, color=COLORS[scenario], lw=1.5)
        axa.plot(years, without_uv, color=COLORS[scenario], lw=1.0, ls=(0, (3, 2)))
    axa.axvspan(2015, 2025, color="#E4E4E4", lw=0)
    axa.axvspan(2041, 2060, color="#EAF1F4", lw=0)
    axa.axvspan(2081, 2100, color="#F6E9EC", lw=0)
    axa.set_xlim(2015, 2100)
    # Preserve the original Figure 2d vertical range and annotations.
    axa.set_ylim(0.08, 1.27)
    axa.set_xticks((2020, 2040, 2060, 2080, 2100))
    axa.set_xlabel("Year")
    axa.set_ylabel("Habitable Area Fraction")
    scenario_handles = [Line2D([0], [0], color=COLORS[s], lw=1.5, label=LABELS[s]) for s in SCENARIOS]
    style_handles = [
        Line2D([0], [0], color="#333333", lw=1.5, label="With direct UV term"),
        Line2D([0], [0], color="#333333", lw=1.0, ls=(0, (3, 2)), label="Without direct UV term"),
    ]
    first = axa.legend(handles=scenario_handles, frameon=False,
                       ncol=3, loc="upper left", bbox_to_anchor=(0.055, 0.995),
                       borderpad=0.0, handlelength=1.65,
                columnspacing=1.15, handletextpad=0.4)
    axa.add_artist(first)
    axa.legend(handles=style_handles, frameon=False, loc="lower left",
               bbox_to_anchor=(0.02, 0.02), borderpad=0.0,
               handlelength=1.65, handletextpad=0.4)
    for x, label in ((2020, "Reference period"),
                     (2050.5, "Mid-century"),
                     (2090.5, "Late-century")):
        axa.text(x, 1.025, label, transform=axa.get_xaxis_transform(),
                 ha="center", va="bottom", fontsize=6.8)
    axa.text(2050.5, 1.035, "Non-monotonic\nHAF ordering\nacross pathways",
             ha="center", va="center", fontsize=6.2, linespacing=1.05)
    axa.text(2090.5, 1.105, "Fastest HAF\ndecline under\nSSP5-8.5",
             ha="center", va="center", fontsize=6.2, linespacing=1.05)
    axa.text(2070.5, 0.245, "Direct UV term\nlowers HAF",
             ha="center", va="center", fontsize=6.2, linespacing=1.05)
    for scenario, gap_year in {"ssp126": 2070, "ssp245": 2074, "ssp585": 2078}.items():
        years, with_uv, without_uv = haf_series[scenario]
        idx = int(np.where(years == gap_year)[0][0])
        axa.annotate("", xy=(gap_year, without_uv[idx]),
                     xytext=(gap_year, with_uv[idx]), zorder=7,
                     arrowprops=dict(arrowstyle="<->", color=COLORS[scenario],
                                     lw=0.9, shrinkA=0, shrinkB=0))

    periods = ("mid", "late")
    positions = {("mid", "ssp126"): 0, ("mid", "ssp245"): 1, ("mid", "ssp585"): 2,
                 ("late", "ssp126"): 4, ("late", "ssp245"): 5, ("late", "ssp585"): 6}
    for period in periods:
        for scenario in SCENARIOS:
            row = next(r for r in sensitivity_rows
                       if r["panel"] == "fixed_chs7_uv_ablation"
                       and r["scenario"] == scenario and r["period"] == period)
            x = positions[(period, scenario)]
            no_uv = float(row["haf_without_direct_uv"])
            full = float(row["haf_full_chs7"])
            axb.plot((x, x), (full, no_uv), color=COLORS[scenario],
                     lw=1.0, alpha=0.72, zorder=1)
            axb.scatter(x, no_uv, s=5.8 ** 2, facecolor="white", edgecolor=COLORS[scenario],
                        linewidth=0.95, zorder=3)
            axb.scatter(x, full, s=5.8 ** 2, facecolor=COLORS[scenario],
                        edgecolor=COLORS[scenario], linewidth=0.95, zorder=4)
    axb.set_xticks((1, 5), ("Mid-century", "Late-century"))
    axb.set_xlim(-0.7, 6.7)
    axb.set_ylim(0.1, 0.95)
    axb.set_xlabel("Period")
    axb.set_ylabel("Habitable Area Fraction")
    scenario_marker_handles = [
        Line2D([0], [0], marker="o", color=COLORS[s], lw=1.2,
               markerfacecolor=COLORS[s], markeredgecolor=COLORS[s],
               markeredgewidth=0.95, markersize=5.8,
               label=LABELS[s]) for s in SCENARIOS
    ]
    state_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
               markeredgecolor="#555555", markeredgewidth=0.95, markersize=5.8,
               label="Without direct UV term"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#555555",
               markeredgecolor="#555555", markeredgewidth=0.95, markersize=5.8,
               label="With direct UV term"),
    ]
    axb.legend(handles=scenario_marker_handles + state_handles,
               frameon=False, ncol=2, loc="lower left",
               bbox_to_anchor=(0.02, 0.02), borderpad=0.0,
               columnspacing=0.75, handletextpad=0.4)
    axb.text(3.0, 0.52, "Direct UV lowers HAF\nin every comparison",
             ha="center", va="center", fontsize=6.2, linespacing=1.05)

    for scenario in SCENARIOS:
        rows = sorted((r for r in sensitivity_rows
                       if r["panel"] == "weight" and r["scenario"] == scenario),
                      key=lambda r: float(r["x"]))
        axc.plot([float(r["x"]) for r in rows], [float(r["delta_haf"]) for r in rows],
                 color=COLORS[scenario], lw=1.5, marker="o", ms=2.5)
    axc.axhline(0, color="#777777", lw=0.55)
    axc.axvline(0.3059805836740242, color="#555555", lw=0.7, ls=(0, (3, 2)))
    axc.set_xlabel("Prescribed UV weight")
    axc.set_ylabel("Change in HAF")
    axc.legend(handles=scenario_handles, frameon=False, ncol=1,
               loc="lower left", bbox_to_anchor=(0.02, 0.02),
               borderpad=0.0, handlelength=1.65, handletextpad=0.4)
    axc.text(0.085, -0.108, "HAF reduction increases\nwith UV weight",
             ha="center", va="center", fontsize=6.2, linespacing=1.05)
    axc.text(0.302, -0.020, "CRITIC weight", rotation=90,
             ha="right", va="top", fontsize=6.0, color="#555555")

    for scenario in SCENARIOS:
        rows = sorted((r for r in sensitivity_rows
                       if r["panel"] == "threshold" and r["scenario"] == scenario),
                      key=lambda r: float(r["x"]))
        axd.plot([float(r["x"]) for r in rows], [float(r["delta_haf"]) for r in rows],
                 color=COLORS[scenario], lw=1.5, marker="o", ms=2.5)
    axd.axhline(0, color="#777777", lw=0.55)
    axd.axvline(90, color="#555555", lw=0.7, ls=(0, (3, 2)))
    axd.set_xlabel("Reference threshold percentile")
    axd.set_ylabel("Change in HAF")
    axd.legend(handles=scenario_handles, frameon=False, ncol=3,
                loc="upper center", bbox_to_anchor=(0.445, 0.940),
               borderpad=0.0, handlelength=1.65,
               columnspacing=0.75, handletextpad=0.4)
    axd.text(84.0, -0.128,
              "The direct UV effect remains\nnegative across thresholds",
             ha="center", va="center", fontsize=6.2, linespacing=1.05)
    axd.text(89.75, -0.020, "90th percentile threshold", rotation=90,
              ha="right", va="top", fontsize=6.0, color="#555555")

    # Place each panel letter independently in genuine whitespace.
    letter_positions = {
        "a": (0.020, 0.965),
        "b": (0.020, 0.960),
        "c": (0.020, 0.805),
        "d": (0.020, 0.865),
    }
    for letter, ax in (("a", axa), ("b", axb), ("c", axc), ("d", axd)):
        x, y = letter_positions[letter]
        ax.text(x, y, letter, transform=ax.transAxes,
                fontsize=10.5, fontweight="bold", va="top")

    stem = "Figure3"
    fig.savefig(output / f"{stem}.png", dpi=600, facecolor="white",
                bbox_inches="tight", pad_inches=0.035)
    fig.savefig(output / f"{stem}.pdf", facecolor="white",
                bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)
    print(output / f"{stem}.png")
    print(output / f"{stem}.pdf")


if __name__ == "__main__":
    main()

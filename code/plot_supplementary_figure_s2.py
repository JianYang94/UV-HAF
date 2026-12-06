"""Figure 2: direct UV effects and standardized IPCC AR6 regional outcomes."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cartopy
import cartopy.crs as ccrs
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import regionmask
from matplotlib.colors import BoundaryNorm, ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator


SSPS = ("ssp126", "ssp245", "ssp585")
LABELS = {"ssp126": "SSP1-2.6", "ssp245": "SSP2-4.5", "ssp585": "SSP5-8.5"}
COLORS = {"ssp126": "#0072B2", "ssp245": "#E69F00", "ssp585": "#CC79A7"}


def longitude_label(x):
    lon = ((x - 90.0 + 180.0) % 360.0) - 180.0
    if np.isclose(abs(lon), 180.0):
        return "180°"
    if np.isclose(lon, 0.0):
        return "0°"
    return f"{int(round(abs(lon)))}°{'E' if lon > 0 else 'W'}"


def latitude_label(y):
    if np.isclose(y, 0.0):
        return "0°"
    return f"{int(round(abs(y)))}°{'N' if y > 0 else 'S'}"


def style_map_axis(ax):
    ax.set_global()
    major_x = np.arange(-180, 181, 30)
    minor_x = np.arange(-180, 181, 10)
    major_y = np.arange(-90, 91, 30)
    ax.set_xticks(major_x)
    ax.set_yticks(major_y)
    ax.xaxis.set_minor_locator(FixedLocator(minor_x))
    ax.set_xticklabels([longitude_label(x) for x in major_x])
    ax.set_yticklabels([latitude_label(y) for y in major_y])
    ax.tick_params(
        axis="both", which="major", direction="out", top=True, right=True,
        labeltop=False, labelright=False, length=3.4, width=0.78,
        pad=1.8, labelsize=5.2,
    )
    ax.tick_params(
        axis="x", which="minor", direction="out", top=True, bottom=True,
        length=2.2, width=0.65,
    )
    ax.tick_params(axis="y", which="minor", left=False, right=False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(0.85)


def parse_args():
    parser = argparse.ArgumentParser(description="Draw mid-century Supplementary Figure S2.")
    parser.add_argument(
        "--repo-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--c-style", choices=("bars", "profile", "dotrange"), default="dotrange",
        help="Draw panel c as grouped bars, scenario profiles, or a horizontal dot-range plot.",
    )
    parser.add_argument(
        "--d-style", choices=("bars", "dotrange", "lollipop"), default="lollipop",
        help="Draw panel d as grouped bars, a horizontal dot-range plot, or grouped lollipops.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    root = args.repo_root.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source_dir = root / "data" / "derived"
    cache_dir = source_dir / "regionmask_cache"
    regionmask.set_options(cache_dir=cache_dir)

    data = np.load(source_dir / "Figure2_regional_source_fields_0p5deg.npz")
    lat = np.asarray(data["lat"], float)
    lon = np.asarray(data["lon"], float)
    land = np.asarray(data["land"], bool)
    natural_earth_land = np.load(
        root / "code" / "haf_core" / "released" / "land_mask_0p5deg.npz"
    )["mask"].astype(bool)
    area = np.asarray(data["cell_area_km2"], float)
    period = "mid"
    direct = np.stack(
        [np.asarray(data[f"direct_uv_{scenario}_{period}"], float) for scenario in SSPS]
    )
    adverse = np.stack(
        [np.asarray(data[f"adverse_flip_{scenario}_{period}"], bool) for scenario in SSPS]
    )

    median_direct = np.nanmedian(direct, axis=0)
    sign_agreement = land & (
        np.all(direct > 0, axis=0) | np.all(direct < 0, axis=0)
    )
    adverse_count = np.sum(adverse, axis=0)
    pathway_class = np.full(land.shape, np.nan)
    pathway_class[land & (adverse_count == 1) & adverse[0]] = 1
    pathway_class[land & (adverse_count == 1) & adverse[1]] = 2
    pathway_class[land & (adverse_count == 1) & adverse[2]] = 3
    pathway_class[land & (adverse_count >= 2)] = 4

    regions = regionmask.defined_regions.ar6.land
    region_grid = np.asarray(regions.mask(lon, lat), float)
    records = []
    for number, abbreviation, name in zip(regions.numbers, regions.abbrevs, regions.names):
        mask = land & (region_grid == number)
        denominator = float(np.sum(area[mask]))
        if denominator <= 0:
            continue
        means = []
        fractions = []
        for scenario_index, scenario in enumerate(SSPS):
            valid = mask & np.isfinite(direct[scenario_index])
            means.append(
                float(
                    np.sum(direct[scenario_index][valid] * area[valid])
                    / np.sum(area[valid])
                )
            )
            fractions.append(
                float(100.0 * np.sum(area[mask & adverse[scenario_index]]) / denominator)
            )
        records.append(
            {
                "number": int(number),
                "abbreviation": str(abbreviation),
                "name": str(name),
                "area_million_km2": denominator / 1.0e6,
                "mean_reclassified_fraction": float(np.mean(fractions)),
                "direct": means,
                "fraction": fractions,
            }
        )

    records.sort(key=lambda item: item["mean_reclassified_fraction"], reverse=True)
    selected = records[:6]
    selected_numbers = [item["number"] for item in selected]
    abbreviations = [item["abbreviation"] for item in selected]
    regional_direct = np.asarray([item["direct"] for item in selected]).T
    regional_fraction = np.asarray([item["fraction"] for item in selected]).T

    cartopy.config["data_dir"] = str(root / "code" / "cartopy_data")
    matplotlib.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 6.4,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.7,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.transparent": False,
        }
    )

    fig = plt.figure(figsize=(7.205, 4.70))
    grid = fig.add_gridspec(
        2, 2, left=0.070, right=0.985, top=0.950, bottom=0.145,
        wspace=0.19, hspace=0.16,
    )
    projection = ccrs.PlateCarree(central_longitude=-90)
    transform = ccrs.PlateCarree()

    # b: common direct-UV CHS response (left column, lower row).
    axa = fig.add_subplot(grid[1, 0], projection=projection)
    axa.pcolormesh(
        lon, lat, np.where(natural_earth_land, 1.0, np.nan),
        cmap=ListedColormap(["#d9d9d9"]), vmin=0.5, vmax=1.5,
        transform=transform, shading="auto", rasterized=True,
    )
    # Use one shared colour scale for the mid- and late-century companion figures.
    period_medians = []
    for comparison_period in ("mid", "late"):
        comparison_direct = np.stack(
            [np.asarray(data[f"direct_uv_{scenario}_{comparison_period}"], float)
             for scenario in SSPS]
        )
        period_medians.append(np.nanmedian(comparison_direct, axis=0))
    limit = max(
        float(np.nanpercentile(np.abs(comparison_median[land]), 98.0))
        for comparison_median in period_medians
    )
    mesh = axa.pcolormesh(
        lon, lat, np.where(land, median_direct, np.nan),
        cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit),
        transform=transform, shading="auto", rasterized=True,
    )
    stride = 7
    sample_lat, sample_lon = np.meshgrid(lat[::stride], lon[::stride], indexing="ij")
    sample = sign_agreement[::stride, ::stride]
    stipple = axa.scatter(
        sample_lon[sample], sample_lat[sample], transform=transform,
        s=1.45 ** 2, color="#111111", alpha=0.78, linewidths=0,
        label="Same sign in all three SSPs",
    )
    style_map_axis(axa)
    axa.coastlines(resolution="110m", linewidth=0.42, color="black")
    axa.legend(
        handles=[stipple],
        loc="lower left", bbox_to_anchor=(0.025, 0.135), frameon=False,
        fontsize=5.2, handletextpad=0.3, borderpad=0.0,
    )

    # a: pathway identity plus the six ranked AR6 regions (left column, upper row).
    axb = fig.add_subplot(grid[0, 0], projection=projection)
    axb.pcolormesh(
        lon, lat, np.where(natural_earth_land, 1.0, np.nan),
        cmap=ListedColormap(["#d9d9d9"]), vmin=0.5, vmax=1.5,
        transform=transform, shading="auto", rasterized=True,
    )
    class_colors = (COLORS["ssp126"], COLORS["ssp245"], COLORS["ssp585"], "#333333")
    axb.pcolormesh(
        lon, lat, pathway_class, cmap=ListedColormap(class_colors),
        norm=BoundaryNorm((0.5, 1.5, 2.5, 3.5, 4.5), 4),
        transform=transform, shading="auto", rasterized=True,
    )
    style_map_axis(axb)
    axb.coastlines(resolution="110m", linewidth=0.42, color="black")
    for rank, item in enumerate(selected, 1):
        number = item["number"]
        mask = region_grid == number
        axb.contour(
            lon, lat, mask.astype(float), levels=[0.5], colors="black",
            linewidths=0.70, transform=transform,
        )
        weights = np.where(mask, area, 0.0)
        total = np.sum(weights)
        label_lat = float(np.sum(lat[:, None] * weights) / total)
        label_lon = float(np.sum(lon[None, :] * weights) / total)
        axb.text(
            label_lon, label_lat, str(rank), transform=transform,
            ha="center", va="center", fontsize=4.2, fontweight="bold",
            color="white", zorder=8,
            bbox={"boxstyle": "circle,pad=0.18", "facecolor": "black",
                  "edgecolor": "white", "linewidth": 0.45, "alpha": 0.92},
        )
    axb.legend(
        handles=[
            Patch(facecolor=class_colors[0], label="SSP1-2.6 only"),
            Patch(facecolor=class_colors[1], label="SSP2-4.5 only"),
            Patch(facecolor=class_colors[2], label="SSP5-8.5 only"),
            Patch(facecolor=class_colors[3], label="At least 2 SSPs"),
        ],
        loc="lower center", bbox_to_anchor=(0.50, 0.135), ncol=4,
        frameon=False, fontsize=4.8, handlelength=0.8,
        handletextpad=0.3, columnspacing=0.55, borderpad=0.0,
    )
    region_key = (
        "AR6 regions\n"
        + "   ".join(f"{rank} {item['abbreviation']}" for rank, item in enumerate(selected[:3], 1))
        + "\n"
        + "   ".join(f"{rank} {item['abbreviation']}" for rank, item in enumerate(selected[3:], 4))
    )
    axb.text(
        0.34, 0.52,
        region_key,
        transform=axb.transAxes, ha="center", va="center",
        fontsize=5.2, linespacing=1.15,
    )

    # c-d: the same six standard regions and the same SSP ordering (right column).
    axc = fig.add_subplot(grid[0, 1])
    axd = fig.add_subplot(grid[1, 1])
    x = np.arange(len(selected))
    region_tick_labels = [f"{rank}  {abbr}" for rank, abbr in enumerate(abbreviations, 1)]
    width = 0.23
    if args.c_style == "bars":
        for scenario_index, scenario in enumerate(SSPS):
            offset = (scenario_index - 1) * width
            axc.bar(
                x + offset, regional_direct[scenario_index], width=width,
                color=COLORS[scenario], label=LABELS[scenario], zorder=3,
            )
    elif args.c_style == "profile":
        for scenario_index, scenario in enumerate(SSPS):
            axc.plot(
                x, regional_direct[scenario_index], color=COLORS[scenario],
                marker="o", markersize=4.0, markeredgecolor="white",
                markeredgewidth=0.45, linewidth=1.15,
                label=LABELS[scenario], zorder=3,
            )

    else:
        y_c = np.arange(len(selected))
        minima_c = np.nanmin(regional_direct, axis=0)
        maxima_c = np.nanmax(regional_direct, axis=0)
        axc.hlines(y_c, minima_c, maxima_c, color="#b8b8b8", linewidth=1.15,
                   zorder=1)
        offsets_c = (-0.15, 0.0, 0.15)
        for scenario_index, scenario in enumerate(SSPS):
            axc.scatter(
                regional_direct[scenario_index], y_c + offsets_c[scenario_index],
                s=5.8 ** 2, color=COLORS[scenario], edgecolor=COLORS[scenario],
                linewidth=0.95, label=LABELS[scenario], zorder=3,
            )
        axc.set_yticks(y_c, region_tick_labels)
        axc.invert_yaxis()
        axc.set_xlabel("Mean direct UV contribution to CHS")
        direct_min = float(np.nanmin(regional_direct))
        direct_max = float(np.nanmax(regional_direct))
        axc.set_xlim(
            min(0.0, direct_min - 0.08 * max(1.0, abs(direct_min))),
            direct_max + 0.08 * max(1.0, abs(direct_max)),
        )

    if args.c_style != "dotrange":
        axc.axhline(0, color="#777777", linewidth=0.65)
        axc.set_ylabel("Mean direct UV contribution to CHS")
        axc.set_xticks(x, region_tick_labels, rotation=0)
        axc.set_xlabel("IPCC AR6 land region")
    axc.set_axisbelow(True)
    for spine in axc.spines.values():
        spine.set_visible(True)
    axc.tick_params(direction="out", top=True, right=True)
    scenario_marker_handles = [
        Line2D([0], [0], marker="o", color=COLORS[s], lw=1.2,
               markerfacecolor=COLORS[s], markeredgecolor=COLORS[s],
               markeredgewidth=0.95, markersize=5.8,
               label=LABELS[s]) for s in SSPS
    ]
    axc.legend(handles=scenario_marker_handles, frameon=False, ncol=1,
               loc="lower left", bbox_to_anchor=(0.02, 0.10),
               borderpad=0.0, columnspacing=0.75, handletextpad=0.4)

    if args.d_style == "bars":
        for scenario_index, scenario in enumerate(SSPS):
            offset = (scenario_index - 1) * width
            axd.bar(x + offset, regional_fraction[scenario_index], width=width,
                    color=COLORS[scenario], label=LABELS[scenario], zorder=3)
        axd.set_xticks(x, region_tick_labels, rotation=0)
        axd.set_xlabel("IPCC AR6 land region")
        axd.set_ylabel("AR6 regional land reclassified by UV (%)")
        axd.set_ylim(-2, 70)
        axd.set_yticks(np.arange(0, 71, 10))
    elif args.d_style == "dotrange":
        y = np.arange(len(selected))
        minima = np.nanmin(regional_fraction, axis=0)
        maxima = np.nanmax(regional_fraction, axis=0)
        axd.hlines(y, minima, maxima, color="#b8b8b8", linewidth=1.15,
                   zorder=1)
        offsets = (-0.15, 0.0, 0.15)
        for scenario_index, scenario in enumerate(SSPS):
            axd.scatter(regional_fraction[scenario_index], y + offsets[scenario_index],
                        s=25, color=COLORS[scenario], edgecolor="white",
                        linewidth=0.45, label=LABELS[scenario], zorder=3)
        axd.set_yticks(y, region_tick_labels)
        axd.invert_yaxis()
        axd.set_xlabel("Regional land reclassified by UV (%)")
        axd.set_xlim(0, max(65.0, float(np.nanmax(regional_fraction)) * 1.08))
    else:
        offsets = (-0.22, 0.0, 0.22)
        for scenario_index, scenario in enumerate(SSPS):
            xpos = x + offsets[scenario_index]
            values = regional_fraction[scenario_index]
            axd.vlines(
                xpos, 0, values, color=COLORS[scenario], alpha=0.72,
                linewidth=1.0, zorder=2,
            )
            axd.scatter(
                xpos, values, s=5.8 ** 2, color=COLORS[scenario],
                edgecolor=COLORS[scenario], linewidth=0.95,
                label=LABELS[scenario], zorder=3,
            )
        axd.set_xticks(x, region_tick_labels, rotation=0)
        axd.set_xlabel("IPCC AR6 land region")
        axd.set_ylabel("Regional land reclassified by UV (%)", labelpad=2.0)
        # Keep zero-valued markers fully inside the panel instead of clipping
        # their lower halves against the bottom spine.
        axd.set_ylim(-2.5, 70)
        axd.set_yticks(np.arange(0, 71, 10))
    axd.set_axisbelow(True)
    for spine in axd.spines.values():
        spine.set_visible(True)
    axd.tick_params(direction="out", top=True, right=True)
    d_scenario_handles = [
        Line2D([0], [0], marker="o", color=COLORS[s], lw=1.2,
               markerfacecolor=COLORS[s], markeredgecolor=COLORS[s],
               markeredgewidth=0.95, markersize=5.8,
               label=LABELS[s]) for s in SSPS
    ]
    if args.d_style == "dotrange":
        axd.legend(handles=d_scenario_handles, frameon=False, ncol=3,
                   loc="upper center", bbox_to_anchor=(0.50, 0.985),
                   borderpad=0.0, columnspacing=0.75, handletextpad=0.4)
    else:
        axd.legend(handles=d_scenario_handles, frameon=False, ncol=3,
                   loc="upper center", bbox_to_anchor=(0.50, 0.985),
                   borderpad=0.0, columnspacing=0.75, handletextpad=0.4)

    # Match the right-column row geometry to the actual projected-map boxes.
    # Cartopy shortens map axes to preserve the global-map aspect ratio; the
    # ordinary chart axes must therefore be aligned explicitly after drawing.
    fig.canvas.draw()
    top_map_pos = axb.get_position()
    bottom_map_pos = axa.get_position()
    cpos = axc.get_position()
    dpos = axd.get_position()
    axc.set_position([cpos.x0, top_map_pos.y0, cpos.width, top_map_pos.height])
    axd.set_position([dpos.x0, bottom_map_pos.y0, dpos.width, bottom_map_pos.height])

    # Match the compact vertical rhythm used by the accepted map figures.
    axa.set_position(axa.get_position().translated(0.0, 0.025))
    axd.set_position(axd.get_position().translated(0.0, 0.025))

    # Use the same internal panel-letter treatment as the accepted main figures.
    for letter, ax in zip("abcd", (axb, axa, axc, axd)):
        ax.text(
            0.085, 0.990, letter, transform=ax.transAxes,
            fontsize=10.5, fontweight="bold", ha="left", va="top",
            clip_on=True,
        )

    # Keep panel b at the same size as panel a and place its colour bar in the
    # lower margin instead of allowing Matplotlib to shrink the map panel.
    fig.canvas.draw()
    bpos = axa.get_position()
    cax = fig.add_axes([
        bpos.x0 + 0.055 * bpos.width,
        bpos.y0 - 0.046,
        0.89 * bpos.width,
        0.012,
    ])
    colorbar = fig.colorbar(mesh, cax=cax, orientation="horizontal", extend="both")
    colorbar.set_label("Median direct UV contribution to CHS", labelpad=1.5)
    colorbar.ax.tick_params(labelsize=5.2, length=2.8, width=0.75, pad=2.0)

    period_tag = "mid_2041_2060" if period == "mid" else "late_2081_2100"
    style_tag = f"{args.c_style}_{args.d_style}"
    stem = "Supplementary_Figure_S2"
    png = output / f"{stem}.png"
    pdf = output / f"{stem}.pdf"
    fig.savefig(png, dpi=600, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(pdf, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)

    table_prefix = "figureS2" if period == "mid" else "figure2"
    table = output / f"{table_prefix}_ar6_regional_metrics_{period_tag}_v4.csv"
    with table.open("w", encoding="utf-8", newline="") as stream:
        fields = [
            "period", "rank", "ar6_number", "ar6_abbreviation", "ar6_name",
            "region_area_million_km2", "scenario",
            "mean_direct_uv_contribution", "reclassified_land_percent",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for rank, item in enumerate(selected, 1):
            for scenario_index, scenario in enumerate(SSPS):
                writer.writerow(
                    {
                        "period": "2041-2060" if period == "mid" else "2081-2100",
                        "rank": rank,
                        "ar6_number": item["number"],
                        "ar6_abbreviation": item["abbreviation"],
                        "ar6_name": item["name"],
                        "region_area_million_km2": item["area_million_km2"],
                        "scenario": LABELS[scenario],
                        "mean_direct_uv_contribution": item["direct"][scenario_index],
                        "reclassified_land_percent": item["fraction"][scenario_index],
                    }
                )

    print(png)
    print(pdf)
    print(table)
    print("Selected AR6 regions:")
    for rank, item in enumerate(selected, 1):
        print(rank, item["abbreviation"], item["name"], item["mean_reclassified_fraction"])


if __name__ == "__main__":
    main()

"""Create figures for Holdridge Life Zones paper"""

from pathlib import Path
import subprocess

import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt

import holdridge_life_zones.plotting as plotting
import holdridge_life_zones.analysis as analysis
import holdridge_life_zones.processing as proc
from holdridge_life_zones.utils import load_zone_style

DATA_DIR = Path(__file__).resolve().parents[2] / "package_data"
PLOT_DIR = Path(__file__).resolve().parents[2] / "plots"
PLOT_DIR.mkdir(exist_ok=True)

HYPERTROPICAL_ZONES = [
    "hypertropical desert",
    "hypertropical dry forest",
    "hypertropical forest",
    "boreal desert",
]


def plot_figure1(data_dir, out_dir, style):
    zones = [
        xr.open_dataarray(data_dir / f"modal_zone_370_{yr}.nc")
        for yr in (2000, 2050, 2095)
    ]
    plotting.plot_multi_holdridge(
        zones,
        ["a) 2000", "b) 2050", "c) 2095"],
        style["colors"],
        highlight_no_analog=True,
    )
    plt.savefig(out_dir / "Figure1a-c.png", dpi=300, bbox_inches="tight")


def plot_figure2(data_dir, out_dir, style, exclude_zones):
    land_area_means_370 = pd.read_csv(data_dir / "net_means_370.csv")
    gross_means_370 = pd.read_csv(data_dir / "gross_means_370.csv")
    plotting.plot_land_area_change(
        land_area_means_370, gross_means_370, style["zones"], exclude_zones
    )
    plt.savefig(out_dir / "Figure2.png", dpi=300, bbox_inches="tight")


def plot_extended_data_figure1(data_dir, out_dir, style, exclude_zones):
    df_prop_370 = pd.read_csv(data_dir / "prop_diffs_370.csv")
    plotting.plot_prop_change(df_prop_370, style["zones"], exclude_zones)
    plt.savefig(out_dir / "ExtendedDataFig1.png", dpi=300, bbox_inches="tight")


def plot_extended_data_figure2(data_dir, out_dir, style):
    zones = [
        xr.open_dataarray(data_dir / f"modal_zone_370_{yr}.nc")
        for yr in (2000, 2050, 2095)
    ]
    plotting.plot_multi_holdridge(
        zones,
        ["a) 2000", "b) 2050", "c) 2095"],
        style["colors"],
        highlight_no_analog=True,
        polar=True,
        nrows=2,
        ncols=2,
        legend=True,
        labels=style["zones"],
    )
    plt.savefig(out_dir / "ExtendedDataFig2.png", dpi=300, bbox_inches="tight")


def plot_extended_data_figure3(data_dir, out_dir):
    over_30 = xr.open_dataset(data_dir / "temperature_exceedance_370.nc")
    over_30_df = pd.read_csv(data_dir / "prop_temperature_exceedance_370.csv")
    plotting.plot_prob_exceedance(over_30, [1967, 2050, 2095], over_30_df)
    plt.savefig(out_dir / "ExtendedDataFig3.png", dpi=300, bbox_inches="tight")


def plot_extended_data_figure4(data_dir, out_dir):
    clim_trends_370 = xr.open_dataset(data_dir / "clim_trends_bundle_370.nc")

    precip_rate = analysis.slope_to_pct(clim_trends_370.precip_trend_mn)
    precip_mask = xr.where(clim_trends_370.precip_trend_s2n < 1, 1, 0)

    aridity_rate = analysis.slope_to_pct(clim_trends_370.aridity_trend_mn)
    aridity_mask = xr.where(clim_trends_370.aridity_trend_s2n < 1, 1, 0)

    plotting.plot_trend(
        [precip_rate, aridity_rate],
        ["Precipitation", "Aridity"],
        ["%", "%"],
        ["BrBG", "BrBG_r"],
        panel_labels=["a)", "b)"],
        vmin=-60,
        vmax=60,
        masks=[precip_mask, aridity_mask],
        extend_type="both",
    )
    plt.savefig(out_dir / "ExtendedDataFig4.png", dpi=300, bbox_inches="tight")


def plot_extended_data_figure5(data_dir, out_dir):

    clim_trends_370 = xr.open_dataset(data_dir / "clim_trends_bundle_370.nc")
    hlz_ens_370 = xr.open_dataset(data_dir / "hlz_ds_agg_370.nc")

    y2000 = hlz_ens_370.holdridge_agg_zone.sel(year=2000)
    y2095 = hlz_ens_370.holdridge_agg_zone.sel(year=2095)
    stable = (y2000 == y2095).mean(dim="ensemble")
    stable_mask = stable > 0.75

    plotting.plot_trend(
        clim_trends_370.climate_trend_mn,
        "Climate Space",
        "dimensionless",
        "viridis",
        vmin=0,
        vmax=1.5,
        masks=stable_mask,
        hatch_color="#D3D3D3",
    )
    plt.savefig(out_dir / "ExtendedDataFig5.png", dpi=300, bbox_inches="tight")


def plot_figure3(data_dir, out_dir):
    try:
        subprocess.run(
            ["Rscript", str(Path(__file__).parent / "figure3_sankey.R"), str(data_dir), str(out_dir)],
            check=True
        )
    except FileNotFoundError:
        print("WARNING: Rscript not found; skipping Figure 3 (Sankey). "
              "Install R or run figure3_sankey.R manually.")


def plot_figure4(data_dir, out_dir):
    prob_370 = xr.open_dataset(data_dir / "prob_persistent_shifts_370.nc")
    decades = [2000, 2020, 2040, 2060, 2080, 2100]
    plotting.plot_persistent_zone_changes(prob_370.prob, decades)
    plt.savefig(out_dir / "Figure4.png", dpi=300, bbox_inches="tight")


def plot_extended_data_figure6(data_dir, out_dir):
    prob_df = pd.read_csv(data_dir / "prob_persistent_370.csv")
    plotting.plot_prop_land_area_prob(prob_df)
    plt.savefig(out_dir / "ExtendedDataFig6.png", dpi=300, bbox_inches="tight")


def plot_extended_data_figure7(data_dir, out_dir):
    agree_frac_2095 = xr.open_dataset(data_dir / "agree_frac_370_2095.nc")
    plotting.plot_classification_agreement(agree_frac_2095.agreement_fraction)
    plt.savefig(out_dir / "ExtendedDataFig7.png", dpi=300, bbox_inches="tight")


def plot_figure5(data_dir, out_dir, style):
    north_migration_df_370 = pd.read_csv(data_dir / "boreal_migration_df_north_370.csv")
    hlz_agg_370 = xr.open_dataset(data_dir / "hlz_ds_agg_370.nc")

    lat_lons = [(67.56664649, 201.9054013), (56.635799, 260.051697)]
    names = ["b) Brooks Range, AK", "c) Manitoba, Canada"]
    da_list, name_list = proc.get_site_das(
        names, lat_lons, hlz_agg_370.holdridge_agg_zone
    )

    plotting.plot_migration_over_sites(
        north_migration_df_370,
        da_list,
        name_list,
        style["color_dict"],
        style["label_dict"],
    )
    plt.savefig(out_dir / "Figure5.png", dpi=300, bbox_inches="tight")


def plot_extended_data_figure8(data_dir, out_dir):
    south_migration_df_370 = pd.read_csv(data_dir / "boreal_migration_df_south_370.csv")
    plotting.plot_boundary_migration(south_migration_df_370)
    plt.savefig(out_dir / "ExtendedDataFig8.png", dpi=300, bbox_inches="tight")


def plot_figure6(data_dir, out_dir):
    classification_map = xr.open_dataset(data_dir / "avoidance_classification.nc")
    avoidable_df = pd.read_csv(data_dir / "avoidable_df.csv")

    plotting.plot_avoidance_combined(classification_map.classification, avoidable_df)
    plt.savefig(out_dir / "Figure6.png", dpi=300, bbox_inches="tight")


def plot_extended_data_figure9(data_dir, out_dir):
    north_migration_df_126 = pd.read_csv(data_dir / "boreal_migration_df_north_126.csv")
    plotting.plot_boundary_migration(north_migration_df_126, plot_type="spaghetti")
    plt.savefig(out_dir / "ExtendedDataFig9.png", dpi=300, bbox_inches="tight")


def plot_extended_data_figure10(data_dir, out_dir):
    dominant = xr.open_dataset(data_dir / "dominant_driver_370.nc")
    plotting.plot_dominant_driver(dominant.dominant_driver)
    plt.savefig(out_dir / "ExtendedDataFig10.png", dpi=300, bbox_inches="tight")


def plot_all_figures(data_dir, out_dir, style, exclude_zones):

    # main figures
    plot_figure1(data_dir, out_dir, style)
    plot_figure2(data_dir, out_dir, style, exclude_zones)
    plot_figure3(data_dir, out_dir)
    plot_figure4(data_dir, out_dir)
    plot_figure5(data_dir, out_dir, style)
    plot_figure6(data_dir, out_dir)

    # extended data figures
    plot_extended_data_figure1(data_dir, out_dir, style, exclude_zones)
    plot_extended_data_figure2(data_dir, out_dir, style)
    plot_extended_data_figure3(data_dir, out_dir)
    plot_extended_data_figure4(data_dir, out_dir)
    plot_extended_data_figure5(data_dir, out_dir)
    plot_extended_data_figure6(data_dir, out_dir)
    plot_extended_data_figure7(data_dir, out_dir)
    plot_extended_data_figure8(data_dir, out_dir)
    plot_extended_data_figure9(data_dir, out_dir)
    plot_extended_data_figure10(data_dir, out_dir)


def main():
    print(f"Writing figures to {PLOT_DIR}...")
    style = load_zone_style(DATA_DIR)
    plot_all_figures(DATA_DIR, PLOT_DIR, style, HYPERTROPICAL_ZONES)
    print("Done.")


if __name__ == "__main__":
    main()

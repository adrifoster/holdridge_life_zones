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

EXCLUDE_ZONES = [
    "hypertropical desert",
    "hypertropical dry forest",
    "hypertropical forest",
    "boreal desert",
]


def plot_figure1(data_dir, out_dir, style):
    zones = [
        xr.open_dataarray(data_dir / f"modal_zone_245_{yr}.nc")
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
    land_area_means = pd.read_csv(data_dir / "net_means_245.csv")
    gross_means = pd.read_csv(data_dir / "gross_means_245.csv")
    plotting.plot_land_area_change(
        land_area_means, gross_means, style["zones"], exclude_zones,
        ymin=-75, ymax=85
    )
    plt.savefig(out_dir / "Figure2.png", dpi=300, bbox_inches="tight")


def plot_SI_figure6(data_dir, out_dir, style, exclude_zones):
    df_prop = pd.read_csv(data_dir / "prop_diffs_245.csv")
    plotting.plot_prop_change(df_prop, style["zones"], exclude_zones)
    plt.savefig(out_dir / "FigureS6.png", dpi=300, bbox_inches="tight")


def plot_SI_figure7(data_dir, out_dir, style):
    zones = [
        xr.open_dataarray(data_dir / f"modal_zone_245_{yr}.nc")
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
    plt.savefig(out_dir / "FigureS7.png", dpi=300, bbox_inches="tight")


def plot_SI_figure8(data_dir, out_dir):
    over_30 = xr.open_dataset(data_dir / "temperature_exceedance_245.nc")
    over_30_df = pd.read_csv(data_dir / "prop_temperature_exceedance_245.csv")
    plotting.plot_prob_exceedance(over_30, [1967, 2050, 2095], over_30_df)
    plt.savefig(out_dir / "FigureS8.png", dpi=300, bbox_inches="tight")


def plot_SI_figure9(data_dir, out_dir, style):
    hyper_trend_df = pd.read_csv(data_dir / "hypertropical_trends.csv")
    plotting.plot_hypertropical_clim_trends(hyper_trend_df, style)
    plt.savefig(out_dir / "FigureS9.png", dpi=300, bbox_inches="tight")


def plot_SI_figure10(data_dir, out_dir):
    clim_trends = xr.open_dataset(data_dir / "clim_trends_bundle_245.nc")

    precip_rate = analysis.slope_to_pct(clim_trends.precip_trend_mn)
    precip_mask = xr.where(clim_trends.precip_trend_s2n < 1, 1, 0)

    aridity_rate = analysis.slope_to_pct(clim_trends.aridity_trend_mn)
    aridity_mask = xr.where(clim_trends.aridity_trend_s2n < 1, 1, 0)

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
    plt.savefig(out_dir / "FigureS10.png", dpi=300, bbox_inches="tight")


def plot_SI_figure11(data_dir, out_dir):

    clim_trends = xr.open_dataset(data_dir / "clim_trends_bundle_245.nc")
    hlz_ens = xr.open_dataset(data_dir / "hlz_ds_agg_245.nc")

    y2000 = hlz_ens.holdridge_agg_zone.sel(year=2000)
    y2095 = hlz_ens.holdridge_agg_zone.sel(year=2095)
    stable = (y2000 == y2095).mean(dim="ensemble")
    stable_mask = stable > 0.75

    plotting.plot_trend(
        clim_trends.climate_trend_mn,
        "Climate Space",
        "dimensionless",
        "viridis",
        vmin=0,
        vmax=1.5,
        masks=stable_mask,
        hatch_color="#D3D3D3",
    )
    plt.savefig(out_dir / "FigureS11.png", dpi=300, bbox_inches="tight")


def plot_figure3(data_dir, out_dir):
    in_file = 'transition_summary_245.csv'
    try:
        subprocess.run(
            ["Rscript", str(Path(__file__).parent / "figure3_sankey.R"), str(data_dir), str(in_file), str(out_dir), 'Figure3.png'],
            check=True
        )
    except FileNotFoundError:
        print("WARNING: Rscript not found; skipping Figure 3 (Sankey). "
              "Install R or run figure3_sankey.R manually.")


def plot_figure4(data_dir, out_dir):
    prob = xr.open_dataset(data_dir / "prob_persistent_shifts_245.nc")
    decades = [2000, 2020, 2040, 2060, 2080, 2095]
    plotting.plot_persistent_zone_changes(prob.prob, decades)
    plt.savefig(out_dir / "Figure4.png", dpi=300, bbox_inches="tight")


def plot_SI_figure12(data_dir, out_dir):
    prob_df_370 = pd.read_csv(data_dir / "prob_persistent_370.csv")
    prob_df_245 = pd.read_csv(data_dir / "prob_persistent_245.csv")
    plotting.plot_prop_land_area_prob(prob_df_245, prob_df_370)
    plt.savefig(out_dir / "FigureS12.png", dpi=300, bbox_inches="tight")


def plot_SI_figure13(data_dir, out_dir):
    agree_frac_2095 = xr.open_dataset(data_dir / "agree_frac_245_2095.nc")
    plotting.plot_classification_agreement(agree_frac_2095.agreement_fraction)
    plt.savefig(out_dir / "FigureS13.png", dpi=300, bbox_inches="tight")


def plot_figure5(data_dir, out_dir, style):
    north_migration_df = pd.read_csv(data_dir / "boreal_migration_df_north_245.csv")
    hlz_agg = xr.open_dataset(data_dir / "hlz_ds_agg_245.nc")

    lat_lons = [(67.56664649, 201.9054013), (56.635799, 260.051697)]
    names = ["b) Brooks Range, AK", "c) Manitoba, Canada"]
    da_list, name_list = proc.get_site_das(
        names, lat_lons, hlz_agg.holdridge_agg_zone
    )

    plotting.plot_migration_over_sites(
        north_migration_df,
        da_list,
        name_list,
        style["color_dict"],
        style["label_dict"],
    )
    plt.savefig(out_dir / "Figure5.png", dpi=300, bbox_inches="tight")


def plot_SI_figure14(data_dir, out_dir):
    south_migration_df = pd.read_csv(data_dir / "boreal_migration_df_south_245.csv")
    plotting.plot_boundary_migration(south_migration_df)
    plt.savefig(out_dir / "FigureS14.png", dpi=300, bbox_inches="tight")


def plot_figure6(data_dir, out_dir):
    classification_map = xr.open_dataset(data_dir / "avoidance_classification.nc")
    avoidable_df = pd.read_csv(data_dir / "avoidable_df.csv")

    plotting.plot_avoidance_combined(classification_map.classification, avoidable_df)
    plt.savefig(out_dir / "Figure6.png", dpi=300, bbox_inches="tight")


def plot_SI_figure15(data_dir, out_dir):
    north_migration_df_126 = pd.read_csv(data_dir / "boreal_migration_df_north_126.csv")
    plotting.plot_boundary_migration(north_migration_df_126, plot_type="spaghetti")
    plt.savefig(out_dir / "FigureS15.png", dpi=300, bbox_inches="tight")


def plot_SI_figure16(data_dir, out_dir):
    dominant = xr.open_dataset(data_dir / "dominant_driver_245.nc")
    plotting.plot_dominant_driver(dominant.dominant_driver)
    plt.savefig(out_dir / "FigureS16.png", dpi=300, bbox_inches="tight")


def plot_SI_figure17(data_dir, out_dir, style):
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
    plt.savefig(out_dir / "FigureS17.png", dpi=300, bbox_inches="tight")


def plot_SI_figure18(data_dir, out_dir, style):
    hlz_agg_average_126 = xr.open_dataset(data_dir / "hlz_ds_agg_126_average.nc")
    zones = [
        hlz_agg_average_126.holdridge_agg_zone.sel(year=yr)
        for yr in (2000, 2050, 2095)
    ]
    plotting.plot_multi_holdridge(
        zones,
        ["a) 2000", "b) 2050", "c) 2095"],
        style["colors"],
        highlight_no_analog=True,
    )
    plt.savefig(out_dir / "FigureS18.png", dpi=300, bbox_inches="tight")


def plot_SI_figure19(data_dir, out_dir, style, exclude_zones):
    land_area_means = pd.read_csv(data_dir / "net_means_370.csv")
    gross_means = pd.read_csv(data_dir / "gross_means_370.csv")
    plotting.plot_land_area_change(
        land_area_means, gross_means, style["zones"], exclude_zones,
    )
    plt.savefig(out_dir / "FigureS19.png", dpi=300, bbox_inches="tight")


def plot_SI_figure20(data_dir, out_dir, style, exclude_zones):
    land_area_means = pd.read_csv(data_dir / "net_means_126.csv")
    gross_means = pd.read_csv(data_dir / "gross_means_126.csv")
    plotting.plot_land_area_change(
        land_area_means, gross_means, style["zones"], exclude_zones,
        print_error_bars=False,
    )
    plt.savefig(out_dir / "FigureS20.png", dpi=300, bbox_inches="tight")


def plot_SI_figure21(data_dir, out_dir):
    in_file = 'transition_summary_370.csv'
    try:
        subprocess.run(
            ["Rscript", str(Path(__file__).parent / "figure3_sankey.R"), str(data_dir), str(in_file), str(out_dir), 'FigureS21.png'],
            check=True
        )
    except FileNotFoundError:
        print("WARNING: Rscript not found; skipping Figure 3 (Sankey). "
              "Install R or run figure3_sankey.R manually.")


def plot_SI_figure22(data_dir, out_dir):
    in_file = 'transition_summary_126.csv'
    try:
        subprocess.run(
            ["Rscript", str(Path(__file__).parent / "figure3_sankey.R"), str(data_dir), str(in_file), str(out_dir), 'FigureS22.png'],
            check=True
        )
    except FileNotFoundError:
        print("WARNING: Rscript not found; skipping Figure 3 (Sankey). "
              "Install R or run figure3_sankey.R manually.")


def plot_SI_figure23(data_dir, out_dir):
    prob = xr.open_dataset(data_dir / "prob_persistent_shifts_370.nc")
    decades = [2000, 2020, 2040, 2060, 2080, 2095]
    plotting.plot_persistent_zone_changes(prob.prob, decades)
    plt.savefig(out_dir / "FigureS23.png", dpi=300, bbox_inches="tight")


def plot_SI_figure24(data_dir, out_dir, style):
    north_migration_df = pd.read_csv(data_dir / "boreal_migration_df_north_370.csv")
    hlz_agg = xr.open_dataset(data_dir / "hlz_ds_agg_370.nc")

    lat_lons = [(67.56664649, 201.9054013), (56.635799, 260.051697)]
    names = ["b) Brooks Range, AK", "c) Manitoba, Canada"]
    da_list, name_list = proc.get_site_das(
        names, lat_lons, hlz_agg.holdridge_agg_zone
    )

    plotting.plot_migration_over_sites(
        north_migration_df,
        da_list,
        name_list,
        style["color_dict"],
        style["label_dict"],
    )
    plt.savefig(out_dir / "FigureS24.png", dpi=300, bbox_inches="tight")


def plot_all_figures(data_dir, out_dir, style, exclude_zones):

    # main figures
    plot_figure1(data_dir, out_dir, style)
    plot_figure2(data_dir, out_dir, style, exclude_zones)
    plot_figure3(data_dir, out_dir)
    plot_figure4(data_dir, out_dir)
    plot_figure5(data_dir, out_dir, style)
    plot_figure6(data_dir, out_dir)

    # SI figures
    plot_SI_figure6(data_dir, out_dir, style, exclude_zones)
    plot_SI_figure7(data_dir, out_dir, style)
    plot_SI_figure8(data_dir, out_dir)
    plot_SI_figure9(data_dir, out_dir, style)
    plot_SI_figure10(data_dir, out_dir)
    plot_SI_figure11(data_dir, out_dir)
    plot_SI_figure12(data_dir, out_dir)
    plot_SI_figure13(data_dir, out_dir)
    plot_SI_figure14(data_dir, out_dir)
    plot_SI_figure15(data_dir, out_dir)
    plot_SI_figure16(data_dir, out_dir)
    plot_SI_figure17(data_dir, out_dir, style)
    plot_SI_figure18(data_dir, out_dir, style)
    plot_SI_figure19(data_dir, out_dir, style, exclude_zones)
    plot_SI_figure20(data_dir, out_dir, style, exclude_zones)
    plot_SI_figure21(data_dir, out_dir)
    plot_SI_figure22(data_dir, out_dir)
    plot_SI_figure23(data_dir, out_dir)
    plot_SI_figure24(data_dir, out_dir, style)


def main():
    print(f"Writing figures to {PLOT_DIR}...")
    style = load_zone_style(DATA_DIR)
    plot_all_figures(DATA_DIR, PLOT_DIR, style, EXCLUDE_ZONES)
    print("Done.")


if __name__ == "__main__":
    main()

"""Create figures for Holdridge Life Zones paper"""

from pathlib import Path

import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt

import holdridge_life_zones.plotting as plotting
import holdridge_life_zones.analysis as analysis
from holdridge_life_zones.utils import load_zone_style

DATA_DIR = Path(__file__).resolve().parents[2] / "package_data"
PLOT_DIR = Path(__file__).resolve().parents[2] / "plots"
PLOT_DIR.mkdir(exist_ok=True)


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
    plt.close()


def plot_figure2(data_dir, out_dir, style, exclude_zones):
    land_area_means = pd.read_csv(data_dir / "net_means_370.csv")
    gross_means = pd.read_csv(data_dir / "gross_means_370.csv")
    plotting.plot_land_area_change(
        land_area_means, gross_means, style["zones"], exclude_zones
    )
    plt.savefig(out_dir / "Figure2.png", dpi=300, bbox_inches="tight")


def plot_suppfigure1(data_dir, out_dir, style, exclude_zones):
    df_prop_370 = pd.read_csv(data_dir / "prop_diffs_370.csv")
    plotting.plot_prop_change(df_prop_370, style["zones"], exclude_zones)
    plt.savefig(out_dir / "FigureS1.png", dpi=300, bbox_inches="tight")


def plot_suppfigure2(data_dir, out_dir, style):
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
    plt.savefig(out_dir / "FigureS2.png", dpi=300, bbox_inches="tight")
    
    
def plot_suppfigure3(data_dir, out_dir):
    over_30 = xr.open_dataset(data_dir / 'temperature_exceedance_370.nc')
    plotting.plot_prob_exceedance(over_30, [1967, 2050, 2095])
    plt.savefig(out_dir / "FigureS3.png", dpi=300, bbox_inches="tight")
    

def plot_suppfigure4(data_dir, out_dir):
    over_30_df = pd.read_csv(data_dir / "prop_temperature_exceedance_370.csv")
    plotting.plot_temp_exceedance_over_time(over_30_df)
    plt.savefig(out_dir / 'FigureS4.png', dpi=300, bbox_inches='tight')
    
def plot_suppfigure5(data_dir, out_dir):
    clim_trends = xr.open_dataset(data_dir / "clim_trends_bundle_370.nc")
    
    precip_rate = analysis.slope_to_pct(clim_trends.precip_trend_mn)
    precip_mask = xr.where(clim_trends.precip_trend_s2n < 1, 1, 0)
    
    aridity_rate = analysis.slope_to_pct(clim_trends.aridity_trend_mn)
    aridity_mask = xr.where(clim_trends.aridity_trend_s2n < 1, 1, 0)
    
    plotting.plot_trend(
        [precip_rate, aridity_rate],
        ['Precipitation', 'Aridity'],
        ['%', '%'],
        ['BrBG', 'BrBG_r'],
        panel_labels=["a)", "b)"],
        vmin=-60,
        vmax=60,
        masks=[precip_mask, aridity_mask]
    )
    plt.savefig(out_dir / 'FigureS5.png', dpi=300, bbox_inches='tight')
    
    
def plot_suppfigure6(data_dir, out_dir):
    hlz_ens_370 = xr.open_dataset(data_dir / 'hlz_ds_agg_370.nc')
    clim_trends = xr.open_dataset(data_dir / "clim_trends_bundle_370.nc")
    
    y2000 = hlz_ens_370.holdridge_agg_zone.sel(year=2000)
    y2095 = hlz_ens_370.holdridge_agg_zone.sel(year=2095)
    stable = (y2000 == y2095).mean(dim='ensemble')
    stable_mask = stable > 0.75
    
    plotting.plot_trend(
        clim_trends.climate_trend_mn,
        'Climate Space',
        'dimensionless',
        'viridis',
        vmin=0,
        vmax=1.5,
        masks=stable_mask,
        hatch_color="#D3D3D3"
    )
    plt.savefig(out_dir / 'FigureS6.png', dpi=300, bbox_inches='tight')
    
    
def plot_figure4(data_dir, out_dir):
    prob_370 = xr.open_dataset(data_dir / 'prob_persistent_shifts_370.nc')
    decades = [2000, 2020, 2040, 2060, 2080, 2100]
    plotting.plot_persistent_zone_changes(prob_370.num_changes, decades)
    plt.savefig(out_dir / 'Figure4.png', dpi=300, bbox_inches='tight')
    
    
def plot_suppfigure7(data_dir, out_dir):
    prob_df = pd.read_csv(data_dir / "prob_persistent_370.csv")
    plotting.plot_prop_land_area_prob(prob_df)
    plt.savefig(out_dir / 'FigureS7.png', dpi=300, bbox_inches='tight')
    
    
def plot_suppfigure8(data_dir, out_dir):
    agree_frac = xr.open_dataset(data_dir / "agree_frac_370_2095.nc")
    plotting.plot_classification_agreement(agree_frac.modal_zone)
    plt.savefig(out_dir / 'FigureS8.png', dpi=300, bbox_inches='tight')


def main():
    print(f"Writing figures to {PLOT_DIR}...")
    style = load_zone_style(DATA_DIR)
    plot_figure1(DATA_DIR, PLOT_DIR, style)
    print("Done.")



if __name__ == "__main__":
    main()

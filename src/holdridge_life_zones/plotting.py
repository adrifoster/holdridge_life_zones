import math
import os
import numpy as np
import seaborn as sns
import xarray as xr
import matplotlib
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from matplotlib.colors import BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap
import cartopy.crs as ccrs
import matplotlib.colors as mcolors
import cartopy.feature as cfeature
import matplotlib

_TEMP_COLS =  ['#1C3899', '#356CB2', '#50ACCC', '#A2E5D7', '#E5EAA8', 
               '#CBB94A', '#A66B20', '#7E1902', '#410000']
_PRECIP_COLS = ['#ECEBCD', '#CFD29C', '#A7B7A7', '#819FB4', '#5C86BE', 
               '#376BB2', '#284579', '#2D194C']
_PET_COLS = ['#013F4C', '#184E3E', '#305E30', '#4E721E', '#758923', 
               '#A99B27', '#DEC459', '#FFE599']
_ARIDITY_COLS = ['#042060', '#014A85', '#498EB2', '#BCD6E3', '#E4D7BD', '#BA9A57',
             '#8B530D', '#601200']
_TEMP_ZONE_COLS = ['#1C3899', '#50ACCC', '#A2E5D7', '#E5EAA8', '#CBB94A', '#A66B20',
             '#7E1902']
_ALT_ZONE_COLS = ['#1C3899', '#50ACCC', '#A2E5D7', '#E5EAA8', '#CBB94A', '#A66B20',
             'white']
_LAT_ZONES = ['polar', 'subpolar', 'boreal', 'cool temperate', 'warm temperate',
                         'subtropical', 'tropical']
_ALT_ZONES = ['alvar', 'alpine', 'subalpine', 'montane', 'lower montane',
              'premontane', 'basal']

def get_normalized_palette(cols, levels):
    cmap = matplotlib.colors.ListedColormap(cols)
    norm = mcolors.BoundaryNorm(boundaries=levels, ncolors=cmap.N)
    return norm, cmap

def plot_one_zone(ds, y1, y2, index):
    
    ysub1 = ds.sel(year=y1)
    ysub2 = ds.sel(year=y2)
    da1 = xr.where(ysub1.collapsed_int == index, 1, 0)
    da2 = xr.where(ysub2.collapsed_int == index, 1, 0)
    
    legend_elements = [
        Patch(color="#1B9E77", label="expansion"),
        Patch(color="#D6604D", label="contraction"),
        Patch(color="#2166AC", label="stable")
    ]
    
    transition = xr.where((da1==1) & (da2==1), 3,   # stable
             xr.where((da1==0) & (da2==1), 1,   # appeared
             xr.where((da1==1) & (da2==0), 2,   # disappeared
                      0)))                        # absent both

    colors = ["#C5C1C1", # 0: absent
            "#1B9E77",   # 1: appeared 
            "#D6604D",   # 2: disappeared
            "#2166AC"]   # 3: stable
    cmap = mcolors.ListedColormap(colors)
    bounds = [0,1,2,3,4]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)
   
    figure, ax = plt.subplots(1, 1, figsize=(10, 10),
                          subplot_kw=dict(projection=ccrs.Robinson()),
                          layout="compressed")
    map_function(ax, transition, '', cmap=cmap, norm=norm)
    ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())

    ax.legend(
        handles=legend_elements,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.2),
        ncol=3,
        fontsize=12,
        handlelength=1.5,
        handleheight=1,
        borderpad=0.7
    )

def plot_classified_change(cls):
    categories = {
    0: "Stable",
    1: "Uncertain",
    2: "Likely change",
    }
    colors = ["#00008B", "#F6D94A", "#C12301"]

    cmap = mcolors.ListedColormap(colors)
    bounds = [-0.5, 0.5, 1.5, 2.5]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    figure, ax = plt.subplots(1, 1, figsize=(13, 6),
                            subplot_kw=dict(projection=ccrs.Robinson()),
                            layout="compressed")
    pcm = map_function(ax, cls, '', cmap=cmap, norm=norm)
    ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
    cbar = plt.colorbar(pcm, ticks=[0, 1, 2])
    cbar.ax.set_yticklabels([categories[i] for i in range(3)])
    cbar.set_label("Life Zone Change Classification")   

def plot_change_prob(da):
    figure, ax = plt.subplots(1, 1, figsize=(13, 6),
                          subplot_kw=dict(projection=ccrs.Robinson()),
                          layout="compressed")
    pcm = map_function(ax, da, '2000 - 2100', cmap='viridis', vmin=0.0, vmax=1.0)
    ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())

    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="vertical")
    cbar.set_label("Life Zone Shift Probability", size=12, fontweight="bold")
    
def plot_change_probs(das, names):
    figure, axes = plt.subplots(3, 1, figsize=(20, 10),
                          subplot_kw=dict(projection=ccrs.Robinson()),
                          layout="compressed")
    axes = axes.flatten()
    for i, ax in enumerate(axes):
        
        pcm = map_function(ax, das[i], '', cmap='viridis', vmin=0.0, vmax=1.0)
        ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
        ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
        ax.set_title(names[i])

    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="vertical")
    cbar.set_label("Life Zone Shift Probability", size=12, fontweight="bold")

def plot_multi_holdridge(das, titles, cols, highlight_no_analog=False):
    
    _, axes = plt.subplots(len(das), 1, figsize=(10, 20),
                                subplot_kw=dict(projection=ccrs.Robinson()),
                                layout="compressed")
    cmap = matplotlib.colors.ListedColormap(cols)
    axes = axes.flatten()
    
    for i, da in enumerate(das):
        axes[i].coastlines()
        axes[i].add_feature(
            cfeature.NaturalEarthFeature("physical", "ocean", "110m", facecolor="white")
        )
        axes[i].pcolormesh(
            da.lon,
            da.lat,
            da,
            transform=ccrs.PlateCarree(),
            shading="auto",
            cmap=cmap,
            vmin=-0.5,
            vmax=len(cols)-0.5,
        )
        axes[i].gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
        axes[i].set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
        axes[i].set_title(titles[i])
    
        if highlight_no_analog:
            mask = da.where(da >= 13)
            hatch_layer = axes[i].contourf(
                da.lon, da.lat, mask,
                1,
                hatches=['...'], 
                colors='none',
                alpha=0,
                transform=ccrs.PlateCarree()
            )
            #hatch_layer.set_edgecolor('darkgray')
            #hatch_layer.set_linewidth(0.25)
    

def plot_holdridge(da, cols, labels, year, show_legend=False):
    
    figure, ax = plt.subplots(1, 1, figsize=(13, 6),
                                subplot_kw=dict(projection=ccrs.Robinson()),
                                layout="compressed")
    cmap = matplotlib.colors.ListedColormap(cols)
    ax.coastlines()
    ax.add_feature(
        cfeature.NaturalEarthFeature("physical", "ocean", "110m", facecolor="white")
    )
    pcm = ax.pcolormesh(
        da.lon,
        da.lat,
        da,
        transform=ccrs.PlateCarree(),
        shading="auto",
        cmap=cmap,
        vmin=-0.5,
        vmax=len(cols)-0.5,
    )

    if show_legend:
        patches = [
            mpatches.Patch(color=cols[i], label=labels[i])
            for i in range(len(cols)) 
        ]
        ax.legend(
            handles=patches,
            loc='upper left',
            bbox_to_anchor=(1.1, 1.0),
            ncol=3,
            fontsize='small',
            title="Holdridge Life Zones",
            title_fontsize="medium")
    ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
    plt.title(f"Year {year}")
    
def map_function(
    ax: plt.Axes,
    dat: xr.DataArray,
    title: str,
    cmap: str,
    vmin: float=None,
    vmax: float=None,
    norm=None,
):
    """Plots a color mesh along with coastlines and ocean for a global data array

    Args:
        ax (plt.Axes): axes to plot on
        dat (xr.DataArray): data array to plot
        title (str): title of subplot/axes
        cmap (str): colormap to use
        vmax (float): maximum value for colormap
        vmin (float): minimum value for colormap
    Returns:
        GeoQuadMesh: color mesh
    """


    # add title, coastlines, ocean
    ax.set_title(title, loc="left", fontsize="large", fontweight="bold")
    ax.coastlines()
    ax.add_feature(
        cfeature.NaturalEarthFeature("physical", "ocean", "110m", facecolor="white")
    )
    # plot the color mesh
    pcm = ax.pcolormesh(
        dat.lon,
        dat.lat,
        dat,
        transform=ccrs.PlateCarree(),
        shading="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        norm=norm,
    )
    return pcm

def create_timeseries_maps(ds, ssp, map_dir, var, cols, zones):
    years = np.unique(ds.year)
    for year in years:
        plot_holdridge(ds.sel(year=year)[var], cols, zones, year)
        plt.savefig(os.path.join(map_dir, f"ssp_{ssp}",
                                 f'hlzc_average_{ssp}_y{year}.png'))

def plot_global_spread(da, da_mean, label, units, ylims=None):

    ax = plt.subplot(111)
    ax.spines["top"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.get_xaxis().tick_bottom()
    ax.get_yaxis().tick_left()
    years = da_mean.year
    quantiles = [1, 5, 25]
    cols = ["#c1c4c8", "#989ea4", "#70787f"]
    labels = ["1st-99th percentile", "5th-95th percentile", "25th-75th percentile"]
    for i, quantile in enumerate(quantiles):
        q1 = da.quantile(quantile / 100, dim="ensemble")
        q2 = da.quantile(1 - quantile / 100, dim="ensemble")
        plt.fill_between(years, q1, q2, color=cols[i], label=labels[i])
    plt.plot(years, da_mean, color="black", lw=1, label="Ensemble Mean")
    if ylims is not None:
        plt.ylim(ylims[0], ylims[1])

    plt.grid(
        True,
        which="both",
        axis="y",
        linestyle="--",
        linewidth=0.5,
        color="black",
        alpha=0.3,
    )
    plt.ylabel(f"{label} ({units})", fontsize=11)
    plt.legend(loc="upper left", fontsize=9)

def choose_subplot_dimensions(num_plots: int) -> tuple[int, int]:
    """Chooses a nice array size/dimension for plotting subplots based on the total
    number of input plots

    Args:
        num_plots (int): total number of plots

    Returns:
        tuple[int, int]: nrow, ncol for subplot dimensions
    """

    if num_plots < 2:
        return num_plots, 1
    if num_plots < 11:
        return math.ceil(num_plots / 2), 2
    # I've chosen to have a maximum of 3 columns
    return math.ceil(num_plots / 3), 3

def generate_subplots(
    num_plots: int, row_wise: bool = False
) -> tuple[plt.figure, np.ndarray]:
    """Generates subplots based on the number of input plots and adds ticks for the last axis in
    each column

    Args:
        num_plots (int): number of plots
        row_wise (bool, optional): row wise?. Defaults to False.

    Returns:
        tuple[plt.figure, np.ndarray]: figure, array of axes
    """

    nrow, ncol = choose_subplot_dimensions(num_plots)
    figure, axes = plt.subplots(
        nrow,
        ncol,
        figsize=(8, 5),
        subplot_kw=dict(projection=ccrs.Robinson()),
    )

    if not isinstance(axes, np.ndarray):
        return figure, np.array([axes])
    else:
        axes = axes.flatten(order=("C" if row_wise else "F"))
        for idx, ax in enumerate(axes[num_plots:]):
            figure.delaxes(ax)
            # Turn ticks on for the last ax in each column, wherever it lands
            idx_to_turn_on_ticks = (
                idx + num_plots - ncol if row_wise else idx + num_plots - 1
            )
            for tk in axes[idx_to_turn_on_ticks].get_xticklabels():
                tk.set_visible(True)
        axes = axes[:num_plots]

        return figure, axes
  
def plot_precip_trend(slope_dat, pval_dat):

    n_ensembles = len(slope_dat.ensemble.values)
    ncols = 4
    nrows = int(np.ceil(n_ensembles / ncols))
    
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4*ncols, 3*nrows),
                             subplot_kw=dict(projection=ccrs.Robinson()),
                             layout="compressed")
    axes = axes.flatten()
    
    for i in range(n_ensembles):
        ax = axes[i]
        dat = slope_dat.isel(ensemble=i).precipitation * 81
        #pvals = pval_dat.isel(ensemble=i).precipitation
    
        pcm = map_function(ax, dat, None, cmap='BrBG', norm=None, vmin=-2,
                               vmax=2)
    
        ax.set_title(f"Ensemble {i}", fontsize=10)
        ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
        ax.coastlines()
        ax.gridlines(draw_labels=False, dms=True, x_inline=False, y_inline=False)
    
    for j in range(n_ensembles, len(axes)):
        fig.delaxes(axes[j])
    
    cbar_ax = fig.add_axes([0.25, 0.1, 0.5, 0.02])
    fig.colorbar(pcm, cax=cbar_ax, orientation="horizontal",
                 label="Precipitation Trend (log2(mm)/yr per 81 years)")
    
    plt.tight_layout()
    
def plot_zones(land_area_means, land_area_sds, zones, color_dict, title):
    
    nrow, ncol = choose_subplot_dimensions(len(zones))
    fig, axes = plt.subplots(nrow, ncol, figsize=(8, 5))
    
    axes = axes.flatten()
    for i, zone in enumerate(zones):
        mn_sub = land_area_means.sel(zone_name=zone)
        sd_sub = land_area_sds.sel(zone_name=zone)
    
        axes[i].fill_between(
            mn_sub.year, (mn_sub - sd_sub) / 1E6,
            (mn_sub + sd_sub) / 1E6,
            alpha=0.3, color=color_dict[zone]
        )
        axes[i].plot(mn_sub.year, mn_sub / 1E6, color=color_dict[zone])
        axes[i].set_title(zone)
        axes[i].grid(
            True,
            which="both",
            axis="both",
            linestyle="--",
            linewidth=0.5,
            color="black",
            alpha=0.3,
        )

    fig.supylabel('Land Area (km$^2$x10$^6$)')
    fig.suptitle(title)
    for ax in axes[len(zones):]:
        ax.set_visible(False)
    plt.tight_layout()
    
def plot_biotemperature(dat, sealevel=False,
                        temp_levels=[0.0, 0.375, 0.75, 1.5, 3.0, 6.0, 12.0, 24.0, 30.0],
                        label='Biotemperature'):
    norm, cmap = get_normalized_palette(_TEMP_COLS, temp_levels)
    figure, ax = plt.subplots(1, 1, figsize=(13, 6),
                            subplot_kw=dict(projection=ccrs.Robinson()),
                            layout="compressed")
    pcm = map_function(ax, dat, None, cmap=cmap, norm=norm)
    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="horizontal")
    if sealevel:
        cbar.set_label("Sealevel Biotemperature (ºC)", size=12, fontweight="bold")
    else:
        cbar.set_label(f"{label} (ºC)", size=12, fontweight="bold")
    ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
    
def plot_precipitation(dat):
    precip_levels = [0, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
    norm, cmap = get_normalized_palette(_PRECIP_COLS, precip_levels)
    figure, ax = plt.subplots(1, 1, figsize=(13, 6),
                            subplot_kw=dict(projection=ccrs.Robinson()),
                            layout="compressed")
    pcm = map_function(ax, dat, None, cmap=cmap, norm=norm)
    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="horizontal")
    cbar.set_label("Annual Precipitation (mm yr$^{-1}$)", size=12, fontweight="bold")
    ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
    
def plot_pet(dat):
    pet_levels = [0, 100, 200, 400, 600, 800, 1000, 1400, 1800]
    norm, cmap = get_normalized_palette(_PET_COLS, pet_levels)
    figure, ax = plt.subplots(1, 1, figsize=(13, 6),
                            subplot_kw=dict(projection=ccrs.Robinson()),
                            layout="compressed")
    pcm = map_function(ax, dat, None, cmap=cmap, norm=norm)
    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="horizontal")
    cbar.set_label("Annual PET (mm yr$^{-1}$)", size=12, fontweight="bold")
    ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
    
def plot_aridity(dat):
    aridity_levels = [0.0, 0.25, 0.5, 1.0, 4.0, 8.0, 16, 32]
    norm, cmap = get_normalized_palette(_ARIDITY_COLS, aridity_levels)
    figure, ax = plt.subplots(1, 1, figsize=(13, 6),
                            subplot_kw=dict(projection=ccrs.Robinson()),
                            layout="compressed")
    pcm = map_function(ax, dat, None, cmap=cmap, norm=norm)
    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="horizontal")
    cbar.set_label("Aridity", size=12, fontweight="bold")
    ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
    
def plot_temp_zones(dat, frost_free=None):
    
    cmap = matplotlib.colors.ListedColormap(_TEMP_ZONE_COLS)
    figure, ax = plt.subplots(1, 1, figsize=(13, 6),
                            subplot_kw=dict(projection=ccrs.Robinson()),
                            layout="compressed")
    pcm = map_function(ax, dat, None, cmap=cmap, vmin=-0.5, vmax=6.5)
    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="vertical")
    cbar.set_label("Biotemperature Zone", size=12, fontweight="bold")
    cbar.set_ticks([0, 1, 2, 3, 4, 5, 6])
    cbar.set_ticklabels(_LAT_ZONES)
    ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
    
    if frost_free:
        cs = ax.contour(frost_free.lon, frost_free.lat, 
                        frost_free,
                        levels=[0.5], colors='black', linewidths=1.5,
                        transform=ccrs.PlateCarree())
    
def plot_altitude_zones(dat, frost_free):
    cmap = matplotlib.colors.ListedColormap(_ALT_ZONE_COLS)
    figure, ax = plt.subplots(1, 1, figsize=(13, 6),
                            subplot_kw=dict(projection=ccrs.Robinson()),
                            layout="compressed")
    pcm = map_function(ax, dat, None, cmap=cmap, vmin=-0.5, vmax=6.5)
    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="vertical")
    cbar.set_label("Altitude Zone", size=12, fontweight="bold")
    cbar.set_ticks([0, 1, 2, 3, 4, 5, 6])
    cbar.set_ticklabels(_ALT_ZONES)
    ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
    
    cs = ax.contour(frost_free.lon, frost_free.lat, 
                frost_free,
                levels=[0.5], colors='black', linewidths=1.5,
                transform=ccrs.PlateCarree())
    
def plot_elevation(data):

    bins = [0, 200, 400, 800, 1600, 3200, 4800, 6000]
    elev_cols = ['#379445', '#62BD4E', '#DAD346', '#D89D3B',
                '#C67335', '#A35B24', '#813F1B', '#D1D4D3']
    norm, cmap = get_normalized_palette(elev_cols, bins)
    figure, ax = plt.subplots(1, 1, figsize=(13, 6),
                            subplot_kw=dict(projection=ccrs.Robinson()),
                            layout="compressed")
    pcm = map_function(ax, data, None, cmap=cmap, norm=norm)
    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="horizontal")
    cbar.set_label("Elevation (m)", size=12, fontweight="bold")
    ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
    
def plot_ssp3_land_area_change(df, zones, include_polar=True):
    
    replace_dict = {'historical': '1900',
                    'contemporary': '2000',
                    'midcentury-SSP-370': '2050',
                    'SSP-370': '2100'}
    
    zone_dict = {'supertropical desert': 'hypertropical desert',
                 'supertropical dry forest': 'hypertropical dry forest',
                 'supertropical forest': 'hypertropical forest'}
    
    df['zone_name'] = df['zone_name'].replace(zone_dict)
    
    df['year'] = df['period'].replace(replace_dict)
    df = df[df['year'] != '1900']
    
    if not include_polar:
        df = df[df.zone_name != 'polar desert']

    period_palette = {
        "2000": "#E0901F",
        "2050": "#C7141A",
        "2100": "#78286B"
    }
    plt.figure(figsize=(10, 5))
    ax = sns.barplot(
        data=df,
        y='mean',
        x='zone_name',
        order=[zone for zone in zones if zone in df['zone_name'].values],
        hue_order=['2000', '2050', '2100'],
        palette=period_palette,
        hue='year',
    )
    for bar, (_, row) in zip(ax.patches, df.iterrows()):
        x = bar.get_x() + bar.get_width()/2
        y = bar.get_height()
        ym = row['mean']
        lower = np.maximum(0, ym - row['p05'])
        upper = np.maximum(0, row['p95'] - ym)
        
        plt.errorbar(
            x=x, y=y, yerr=np.array([[lower], [upper]]),
            fmt='none', ecolor='k', elinewidth=1.5, capsize=2
        )
    plt.ylabel("Total Land Area (km$^2$ x10$^6$)")
    plt.xlabel('')
    plt.xticks(rotation=45, ha="right")
    handles, labels = ax.get_legend_handles_labels()
    new_labels = ["2000", "2050", "2100"] 
    ax.legend(handles, new_labels,
              loc="lower center",
              bbox_to_anchor=(1.1, 0.4),
              title="Time Period", title_fontsize=12, fontsize=10)

def plot_land_area_change(df, zones):

    period_palette = {
        "contemporary": "gray",
        "SSP-245": "#E0901F",
        "SSP-370": "#C7141A",
        "SSP-585": "#78286B"
    }
    plt.figure(figsize=(10, 5))
    ax = sns.barplot(
        data=df,
        y='mean',
        x='zone_name',
        order=[zone for zone in zones if zone in df['zone_name'].values],
        hue_order=['contemporary', 'SSP-245', 'SSP-370', 'SSP-585'],
        palette=period_palette,
        hue='period',
    )
    for bar, (_, row) in zip(ax.patches, df.iterrows()):
        x = bar.get_x() + bar.get_width()/2
        y = bar.get_height()
        ym = row['mean']
        lower = ym - row['p05']
        upper = row['p95'] - ym
        
        plt.errorbar(
            x=x, y=y, yerr=np.array([[lower], [upper]]),
            fmt='none', ecolor='k', elinewidth=1.5, capsize=2
        )
    plt.ylabel("Land Area (km$^2$ x10$^6$)")
    plt.xlabel('')
    plt.xticks(rotation=45, ha="right")
    handles, labels = ax.get_legend_handles_labels()
    new_labels = ["Contemporary", "SSP2-4.5", "SSP3-7.0", "SSP5-8.5"] 
    ax.legend(handles, new_labels, title="", title_fontsize=12, fontsize=10)
    plt.title('2000 - 2100 Total Land Area Change')

def plot_heatmap(heatmap_data, show_1to1=False, highlight_df=None):
    
    n = heatmap_data.shape[0]
    row_labels = heatmap_data.index.tolist()
    col_labels = heatmap_data.columns.tolist()
    
    plt.figure(figsize=(10, 8))
    ax = sns.heatmap(
        heatmap_data,
        cmap="YlGnBu",
        annot=False,
        vmin=0, vmax=1,
        fmt=".2f",
        square=True,
        linecolor="#D3D3D3",
        linewidths=0.5,
        cbar_kws={"label": "Mean Transition Probability"}
    )
    
    if show_1to1:
        ax.plot([0, n], [0, n], color="black", linewidth=2)
    
    if highlight_df is not None:
        for _, row in highlight_df.iterrows():
            s = row["source_label"]
            t = row["target_label"]
            if s in row_labels and t in col_labels:
                r = row_labels.index(s)
                c = col_labels.index(t)
                ax.scatter(
                    c+0.5,
                    r+0.5,
                    s=100,
                    facecolor="none",
                    edgecolor="red",
                    linewidth=1.2
                )
    
    plt.ylabel('Source Zone')
    plt.xlabel('Target Zone')
    plt.tight_layout()
    
def plot_climate_space_change(das, titles):
    figure, axes = plt.subplots(3, 1, figsize=(20, 10),
                          subplot_kw=dict(projection=ccrs.Robinson()),
                          layout="compressed")
    axes = axes.flatten()
    for i, ax in enumerate(axes):
        pcm = map_function(ax, das[i], None, cmap='jet', vmin=0.0, vmax=1)
        ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
        ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
        ax.set_title(titles[i])
    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="horizontal")
    cbar.set_label("Climate Space Change", size=12, fontweight="bold")
    
def plot_trend(da, nyrs, label, units, cmap, vmin=None, vmax=None):
    figure, ax = plt.subplots(1, 1, figsize=(13, 6),
                          subplot_kw=dict(projection=ccrs.Robinson()),
                          layout="compressed")
    pcm = map_function(ax, da*nyrs, None, cmap=cmap, vmin=vmin, vmax=vmax)
    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="horizontal")
    cbar.set_label(f"{label} Change ({units})", size=12, fontweight="bold")
    ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
    
def plot_trends(das, titles, nyrs, label, units, cmap, vmin=None, vmax=None):
    figure, axes = plt.subplots(3, 1, figsize=(20, 10),
                          subplot_kw=dict(projection=ccrs.Robinson()),
                          layout="compressed")
    axes = axes.flatten()
    for i, ax in enumerate(axes):
        pcm = map_function(ax, das[i]*nyrs, None, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
        ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
        ax.set_title(titles[i])
    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="horizontal")
    cbar.set_label(f"{label} Change ({units})", size=12, fontweight="bold")

def modify_cmap(cmap_name, bounds):
    # grab the original colormap
    cmap_orig = plt.colormaps.get_cmap(cmap_name)

    # build a new colormap: first color is white, then the rest from the original
    newcolors = cmap_orig(np.linspace(0, 1, 256))
    newcolors[:50, :] = [0.9, 0.9, 0.9, 1]  # force lowest part to white
    custom_cmap = mcolors.ListedColormap(newcolors)
    norm = mcolors.BoundaryNorm(bounds, custom_cmap.N)

    return custom_cmap, norm

def plot_s2n(da, cmap, label, vmin=0, vmax=5):
    figure, ax = plt.subplots(1, 1, figsize=(13, 6),
                          subplot_kw=dict(projection=ccrs.Robinson()),
                          layout="compressed")
    pcm = map_function(ax, da, None, cmap=cmap, vmin=vmin, vmax=vmax)
    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="horizontal")
    cbar.set_label(label, size=12, fontweight="bold")
    ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
    
def plot_s2ns(das, titles, cmap, label, vmin=0, vmax=5):
    figure, axes = plt.subplots(3, 1, figsize=(20, 10),
                          subplot_kw=dict(projection=ccrs.Robinson()),
                          layout="compressed")
    axes = axes.flatten()
    for i, ax in enumerate(axes):
        pcm = map_function(ax, das[i], None, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
        ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
        ax.set_title(titles[i])
    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="horizontal")
    cbar.set_label(label, size=12, fontweight="bold")
    
def plot_it(da, vmin=None, vmax=None, cmap='viridis', sites=None, cbar_label=None):
        
    figure, ax = plt.subplots(1, 1, figsize=(13, 6),
                        subplot_kw=dict(projection=ccrs.Robinson()),
                        layout="compressed")
    pcm = map_function(ax, da, None, cmap=cmap, vmin=vmin,
                       vmax=vmax)
    ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
    if sites is not None:
        ax.scatter(
            sites["Lon"],
            sites["Lat"],
            color="black",
            s=20,
            transform=ccrs.PlateCarree(),   # tell Cartopy these are geographic coords
            zorder=10                        # ensure they sit above the mesh
        )

    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="horizontal")
    cbar.set_label(cbar_label, size=12, fontweight="bold")
    
def plot_migration_speed(disp_speed):
    
    bins = [0, 25, 50, 100, 200, 400, 800, 1000]
    norm = BoundaryNorm(bins, ncolors=plt.cm.plasma.N)
    
    figure, ax = plt.subplots(1, 1, figsize=(13, 6),
                            subplot_kw=dict(projection=ccrs.Robinson()),
                            layout="compressed")
    ax.coastlines()
    ax.add_feature(
        cfeature.NaturalEarthFeature("physical", "ocean", "110m", facecolor="white")
    )
    pcm = ax.pcolormesh(
        disp_speed.lon,
        disp_speed.lat,
        disp_speed,
        transform=ccrs.PlateCarree(),
        shading="auto",
        cmap='plasma',
        norm=norm,
    )
    ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="horizontal")
    cbar.set_label("Required Migration Speed (km/century)", size=12, fontweight="bold")
    
def plot_migration_speeds(das, titles, bins=[0, 25, 50, 100, 200, 400, 800, 1000]):

    norm = BoundaryNorm(bins, ncolors=plt.cm.plasma.N)
    
    figure, axes = plt.subplots(3, 1, figsize=(20, 10),
                          subplot_kw=dict(projection=ccrs.Robinson()),
                          layout="compressed")
    axes = axes.flatten()
    for i, ax in enumerate(axes):
        ax.coastlines()
        ax.add_feature(
            cfeature.NaturalEarthFeature("physical", "ocean", "110m", facecolor="white")
        )
        pcm = ax.pcolormesh(
            das[i].lon,
            das[i].lat,
            das[i],
            transform=ccrs.PlateCarree(),
            shading="auto",
            cmap='plasma',
            norm=norm,
        )
        ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
        ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
        ax.set_title(titles[i])
    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="horizontal")
    cbar.set_label("Required Migration Speed (km century$^{-1}$)", size=12, fontweight="bold")


def plot_temp_exceedance(das, titles, label, vmin=0, vmax=1):
    figure, axes = plt.subplots(3, 1, figsize=(20, 10),
                          subplot_kw=dict(projection=ccrs.Robinson()),
                          layout="compressed")
    axes = axes.flatten()
    for i, ax in enumerate(axes):
        pcm = map_function(ax, das[i], None, cmap='viridis', vmin=vmin, vmax=vmax)
        ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
        ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
        ax.set_title(titles[i])
    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="horizontal")
    cbar.set_label(label, size=12, fontweight="bold")
    
def make_gray_viridis(thresh=0.05, gray=0.6):
    vir = plt.cm.viridis(np.linspace(0, 1, 256))

    # Build segment table
    cdict = {
        "red":   [(0, gray, gray), (thresh, gray, gray)],
        "green": [(0, gray, gray), (thresh, gray, gray)],
        "blue":  [(0, gray, gray), (thresh, gray, gray)],
    }

    # Add viridis from thresh → 1
    x = np.linspace(thresh, 1, vir.shape[0])
    for ch, idx in zip(["red","green","blue"], range(3)):
        cdict[ch] += [(x[i], vir[i, idx], vir[i, idx]) for i in range(len(x))]

    return LinearSegmentedColormap("gray_viridis", cdict)

def plot_persistent_zone_changes(nchanges, baseline_changes, decades, nrow=2, ncol=3):

    # color bar
    bounds = [0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
    colors = ['#BDBEC0', "#415FC5", "#94CEE5", "#FEFFFF", "#F1AA3C", "#E33222"]
    custom_cmap = mcolors.ListedColormap(colors)
    norm = mcolors.BoundaryNorm(bounds, custom_cmap.N)
    
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 13),
                         subplot_kw=dict(projection=ccrs.Robinson()),
                         layout="compressed")
    axes = axes.flatten()

    for i, decade in enumerate(decades):
        da = nchanges.sel(year=decade)
        greater_than_base = da > baseline_changes
        
        pcm = map_function(axes[i], greater_than_base.mean(dim='ensemble'),
                                     None, cmap=custom_cmap, norm=norm)
        
        gls = axes[i].gridlines(draw_labels=True, dms=True, x_inline=False,
                          y_inline=False)
        gls.top_labels = False
        gls.right_labels = False
        
        if i%ncol > 0:
            gls.left_labels = False
        if i < (len(axes) - ncol):
            gls.bottom_labels = False
    
        gls.ylocator = matplotlib.ticker.FixedLocator([-60, -30, 0, 30, 60])
        gls.xlabel_style = {'size': 10}
        gls.ylabel_style = {'size': 10}
        axes[i].set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
        axes[i].set_title(f"By {decade}")

    cbar = fig.colorbar(
        pcm, ax=axes.ravel().tolist(), shrink=0.6, fraction=0.07,
        pad=0.01, 
        orientation="horizontal",
        spacing='proportional', ticks=bounds
    )
    cbar.set_label("Probability of Experiencing Persistent Zone Shift", size=12,
                   fontweight="bold")
    
def plot_ssp3_land_area_change_with_diff(df_summary, df_diff, zones, exclude_zones,
                               include_polar=True):
    
    replace_dict = {'historical': '1900',
                    'contemporary': '2000',
                    'midcentury-SSP-370': '2050',
                    'SSP-370': '2100'}
    
    zone_dict = {'supertropical desert': 'hypertropical desert',
                 'supertropical dry forest': 'hypertropical dry forest',
                 'supertropical forest': 'hypertropical forest'}
    
    df_summary['zone_name'] = df_summary['zone_name'].replace(zone_dict)
    df_diff['zone_name'] = df_diff['zone_name'].replace(zone_dict)
    
    df_summary['year'] = df_summary['period'].replace(replace_dict)
    
    df_summary = df_summary[df_summary['year'] != '1900']
    
    df_prop = df_diff.melt(id_vars=['zone_name'], value_vars=['prop_2050', 'prop_2100'], 
                          var_name='year', value_name='prop_change')
    df_prop['year'] = df_prop['year'].map({'prop_2050': '2050', 'prop_2100': '2100'})
    df_prop['zone_name'] = df_prop['zone_name'].replace(zone_dict)
    df_prop_filtered = df_prop[~df_prop['zone_name'].isin(exclude_zones)]
    
    df_summary = df_summary[df_summary.zone_name != 'boreal desert']
    df_prop_filtered = df_prop_filtered[df_prop_filtered.zone_name != 'boreal desert']
    
    
    if not include_polar:
        df_summary = df_summary[df_summary.zone_name != 'polar desert']
        df_prop_filtered = df_prop_filtered[df_prop_filtered.zone_name != 'polar desert']

    period_palette = {
        "2000": "#E0901F",
        "2050": "#C7141A",
        "2100": "#78286B"
    }
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
    
    sns.barplot(
        data=df_summary,
        x='zone_name',
        y='mean',
        order=[zone for zone in zones if zone in df_summary['zone_name'].values],
        hue_order=['2000', '2050', '2100'],
        palette=period_palette,
        ax=ax1,
        hue='year',
    )
    for bar in ax1.patches:
        x = bar.get_x() + bar.get_width()/2
        y = bar.get_height()
        match = df_summary[np.isclose(df_summary['mean'], y, atol=1e-5)]
        if not match.empty:
            row = match.iloc[0]
            lower = np.maximum(0, row['mean'] - row['p05'])
            upper = np.maximum(0, row['p95'] - row['mean'])
            ax1.errorbar(
                x=x, y=y, yerr=np.array([[lower], [upper]]),
                fmt='none', ecolor='k', elinewidth=1.5, capsize=2
            )
            
    ax1.set_ylabel("Total Land Area (km$^2$ x10$^6$)")
    ax1.set_xlabel('')
    
    sns.boxplot(
        data=df_prop_filtered,
        x='zone_name',
        y='prop_change',
        hue='year',
        order=[zone for zone in zones if zone in df_prop_filtered['zone_name'].values],
        palette=period_palette,
        ax=ax2,
        fliersize=0,
        boxprops={'alpha': 0.5},
        legend=False,
    )
    sns.stripplot(
        data=df_prop_filtered,
        x='zone_name',
        y='prop_change',
        hue='year',
        order=[zone for zone in zones if zone in df_prop_filtered['zone_name'].values],
        palette=period_palette,
        ax=ax2,
        dodge=True,
        alpha=0.4,
        size=3,
        legend=False
    )
    ax2.axhline(0, color='black', lw=1, linestyle='dashed')
    ax2.set_ylabel('Proportion Land Area Change \n from 2000 (%)')
    ax2.set_xlabel(None)

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    ax1.legend(loc="lower center",
               bbox_to_anchor=(1.1, -.2),
               title="Year",
               title_fontsize=12,
               fontsize=10)
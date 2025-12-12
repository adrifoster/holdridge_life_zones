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

def plot_multi_holdridge(das, titles, cols):
    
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
    
def plot_temp_zones(dat, frost_free):
    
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
    
def plot_it(da, vmin=None, vmax=None, cmap='viridis', sites=None):
        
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
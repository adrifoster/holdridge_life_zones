"""Plotting functions"""

import xarray as xr
import pandas as pd
import numpy as np
import string
import math
import seaborn as sns
import matplotlib
import matplotlib.colors as mplcolors
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.patches as mpatches
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator
from matplotlib.colors import ListedColormap, BoundaryNorm


_YEAR_PALETTE_2 = {
    "2000": (150/255, 150/255, 150/255), #"#000000", 
    "2050": "#70A0CD", 
    "2095": "#C47900"  
}

_IPCC_PALETTE = {
    "contemporary": "#B2B2B2",
    "SSP1-2.6": "#70A0CD", 
    "SSP2-4.5": '#f7941a',
    "SSP3-7.0": "#E71D25",
    "SSP5-8.5": "#951B1E",

}

num_to_alpha = dict(enumerate(string.ascii_lowercase, 1))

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
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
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
    return math.ceil(num_plots / 3), 3


def plot_multi_holdridge(das: list[xr.DataArray], titles: list[str],
                         cols: list[str], highlight_no_analog: bool=False,
                         width=10, height=8, polar=False, nrows=3, ncols=1):

    if polar:
        proj = ccrs.NorthPolarStereo()
    else:
        proj=ccrs.Robinson()
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height),
                            subplot_kw=dict(projection=proj),
                            layout='compressed')
    cmap = mplcolors.ListedColormap(cols)
    if nrows == 1:
        axes = [axes] 
    else: 
        axes = axes.flatten()
    
    for i, da in enumerate(das):

        map_function(axes[i], da, titles[i], cmap=cmap, vmin=-0.5, vmax=len(cols)-0.5)
        
        if highlight_no_analog:
            mask = da.where(da >= 13)
            axes[i].contourf(
                da.lon, da.lat, mask,
                1,
                hatches=['...'], 
                colors='none',
                alpha=0,
                transform=ccrs.PlateCarree()
            )
        axes[i].gridlines(draw_labels=False, dms=True, x_inline=False, y_inline=False,
                          alpha=0.5)
        if polar:
            axes[i].set_extent([-180, 180, 50, 89], crs=ccrs.PlateCarree())
        else:
            axes[i].set_extent([-180, 180, -60, 89], crs=ccrs.PlateCarree())
        
    for j in range(len(das), len(axes)):
        fig.delaxes(axes[j])
        
def plot_holdridge(da: xr.DataArray, cols: list[str],
                   highlight_no_analog: bool=False,
                   width=10, height=8, polar=False, ext=None):


    if polar:
        proj = ccrs.NorthPolarStereo()
    else:
        proj=ccrs.Robinson()
    
    fig, ax = plt.subplots(1, 1, figsize=(width, height),
                            subplot_kw=dict(projection=proj),
                            layout='compressed')
    cmap = mplcolors.ListedColormap(cols)
    

    map_function(ax, da, None, cmap=cmap, vmin=-0.5, vmax=len(cols)-0.5)
        
    if highlight_no_analog:
        mask = da.where(da >= 13)
        ax.contourf(
            da.lon, da.lat, mask,
            1,
            hatches=['...'], 
            colors='none',
            alpha=0,
            transform=ccrs.PlateCarree()
            )
    
    ax.gridlines(draw_labels=False, dms=True, x_inline=False, y_inline=False,
                        alpha=0.5)
    if polar:
        ax.set_extent([-180, 180, 50, 89], crs=ccrs.PlateCarree())
    else:
        if ext is None:
            ax.set_extent([-180, 180, -60, 89], crs=ccrs.PlateCarree())
        else:
            ax.set_extent(ext, crs=ccrs.PlateCarree())
            
            
def plot_prop_change(df_diff: pd.DataFrame,
                     zones: list[str], exclude_zones: list[str]):
    
    year_map = {
        'contemporary': '2000',
        'mid-century': '2050',
        'future': '2095'
    }
    
    zone_names = zones.copy()
    zone_names[zone_names == 'polar desert'] = 'arctic & alpine \ndesert'
    
    df_diff['zone_name'] = df_diff['zone_name'].replace({'polar desert': 'arctic & alpine \ndesert'})
    df_diff = df_diff[df_diff.zone_name != 'boreal desert'].copy()
    
    df_prop = df_diff.melt(id_vars=['zone_name'],
                           value_vars=['prop_midcentury', 'prop_future'],
                           var_name='period', value_name='prop_change')
    df_prop['period'] = df_prop['period'].map({'prop_midcentury': '2050', 'prop_future': '2095'})
    df_prop_filtered = df_prop[~df_prop['zone_name'].isin(exclude_zones)]
    order_prop = [z for z in zone_names if z in df_prop_filtered['zone_name'].values]
    
    _, ax = plt.subplots(1, 1, figsize=(9, 8), sharex=True)
    
    sns.boxplot(
        data=df_prop_filtered,
        x='zone_name',
        y='prop_change',
        hue='period',
        order=order_prop,
        palette=_YEAR_PALETTE_2,
        ax=ax,
        fliersize=0,
        boxprops={'alpha': 0.5},
        legend=True,
    )
    sns.stripplot(
        data=df_prop_filtered,
        x='zone_name',
        y='prop_change',
        hue='period',
        order=order_prop,
        palette=_YEAR_PALETTE_2,
        ax=ax,
        dodge=True,
        alpha=0.4,
        size=3,
        legend=False
    )
    ax.axhline(0, color='black', lw=1, linestyle='dashed')
    ax.set_ylabel('Net Land Area Change \n from 2000 (%)', fontsize=11)
    ax.set_xlabel(None)
    

    plt.xticks(rotation=45, ha="right")
    ax.legend(loc="lower center",
               bbox_to_anchor=(1.08, 0.5),
               title="Year",
               title_fontsize=12,
               frameon=False,
               fontsize=10)
    
    ax.tick_params(axis='both', which='major', labelsize=10, direction='out')
    ax.tick_params(axis='both', which='minor', direction='out')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.3, linestyle='--', linewidth=0.5)
    ax.yaxis.set_minor_locator(plt.MultipleLocator(5))

    plt.subplots_adjust(
        right=0.82,   
        hspace=0.12,  
        bottom=0.18, 
    )

         
def plot_land_area_change(df_summary: pd.DataFrame, 
                          gross_means: pd.DataFrame,
                          zones: list[str],
                          exclude_zones: list[str]):
    
    year_map = {
        'contemporary': '2000',
        'mid-century': '2050',
        'future': '2095'
    }
    
    zone_names = zones.copy()
    zone_names[zone_names == 'polar desert'] = 'arctic & alpine \ndesert'
    
    df_summary['zone_name'] = df_summary['zone_name'].replace({'polar desert': 'arctic & alpine \ndesert'})
    gross_means['zone_name'] = gross_means['zone_name'].replace({'polar desert': 'arctic & alpine \ndesert'})
    
    
    df_summary = df_summary[df_summary.zone_name != 'boreal desert'].copy()
    gross_means = gross_means[gross_means.zone_name != 'boreal desert'].copy()
    
    df_summary['period'] = df_summary['period'].map(year_map)
    gross_means_filtered = gross_means[~gross_means['zone_name'].isin(exclude_zones)]
    
    ordered_zones = [zone for zone in zone_names if zone in df_summary['zone_name'].values]

    _, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    sns.barplot(
        data=df_summary,
        x='zone_name',
        y='mean',
        order=ordered_zones,
        hue_order=['2000', '2050', '2095'],
        palette=_YEAR_PALETTE_2,
        ax=ax1,
        hue='period',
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
            
    ax1.set_ylabel("Total Land Area (km$^2$ x10$^6$)", fontsize=11)
    ax1.set_xlabel(None)
    
    gross_periods = gross_means_filtered['year'].unique()
    n_periods = len(gross_periods)
    x_pos = np.arange(len(ordered_zones))
    bar_width = 0.8 / n_periods
    
    for i, period in enumerate(gross_periods):
        df_p = (
            gross_means_filtered[gross_means_filtered['year'] == period]
            .set_index('zone_name')
            .reindex(ordered_zones)
            .reset_index()
        )
        offset = (i - (n_periods - 1) / 2) * bar_width
        color = _YEAR_PALETTE_2[str(period)]
        
        loss_err = [
            (df_p['prop_loss_mean'] - df_p['prop_loss_p05']).abs(),
            (df_p['prop_loss_p95'] - df_p['prop_loss_mean']).abs(),
        ]
        gain_err = [
            (df_p['prop_gain_mean'] - df_p['prop_gain_p05']).abs(),
            (df_p['prop_gain_p95'] - df_p['prop_gain_mean']).abs(),
        ]
        
        ax2.bar(
            x_pos + offset, df_p['prop_loss_mean'], width=bar_width,
            yerr=loss_err, color=color, hatch='//',
            edgecolor='white', capsize=2, error_kw={'elinewidth': 1, 'alpha': 0.7},
        )
        ax2.bar(
            x_pos + offset, df_p['prop_gain_mean'], width=bar_width,
            yerr=gain_err, color=color,
            edgecolor='white', capsize=2, error_kw={'elinewidth': 1, 'alpha': 0.7},
        )
    ax2.axhline(0, color='black', linewidth=0.8)
    ax2.set_ylabel('Percent Land Area \n Change from 2000 (%) \n (gross shifts)', fontsize=11)
    ax2.set_xlabel(None)
    
    loss_gain_handles = [
        Patch(facecolor='white', edgecolor='black', label='gain'),
        Patch(facecolor='white', edgecolor='black', hatch='//', label='loss'),
    ]
    ax2.legend(handles=loss_gain_handles, loc="upper left",
               frameon=False, fontsize=10, title=None, title_fontsize=12)

    plt.xticks(rotation=45, ha="right")
    ax1.legend(loc="lower center",
               bbox_to_anchor=(1.08, -0.16),
               title="Year",
               title_fontsize=12,
               frameon=False,
               fontsize=10)
    
    for ax in (ax1, ax2):
        ax.tick_params(axis='both', which='major', labelsize=10, direction='out')
        ax.tick_params(axis='both', which='minor', direction='out')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(alpha=0.3, linestyle='--', linewidth=0.5)
        
    ax1.yaxis.set_minor_locator(plt.MultipleLocator(1))
    ax2.yaxis.set_minor_locator(plt.MultipleLocator(5))

    plt.subplots_adjust(
        right=0.82,   
        hspace=0.12,  
        bottom=0.18, 
    )
    
def plot_persistent_zone_changes(da, decades, nrow=3, ncol=2):
    
    # color bar
    bounds = [0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]

    colors = [
        '#D3D3D3',
        (254/255, 254/255, 203/255),
        (241/255, 195/255,  95/255),
        (222/255, 116/255,  79/255),
        (126/255,  59/255,  52/255),
        ( 25/255,  25/255,   0/255),
    ]
    custom_cmap = mplcolors.ListedColormap(colors)
    norm = mplcolors.BoundaryNorm(bounds, custom_cmap.N)
    
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 7),
                         subplot_kw=dict(projection=ccrs.Robinson()),
                         layout="compressed")
    axes = axes.flatten()

    for i, decade in enumerate(decades):
        decade_name = decade if decade != 2100 else 2095
        pcm = map_function(axes[i], da.sel(year=decade), f"{num_to_alpha[i+1]}) by {decade_name}", cmap=custom_cmap, norm=norm)
        
        axes[i].gridlines(draw_labels=False, dms=True, x_inline=False, y_inline=False,
                          alpha=0.5)
        axes[i].set_extent([-180, 180, -60, 89], crs=ccrs.PlateCarree())

    cbar = fig.colorbar(
        pcm, ax=axes.ravel().tolist(), shrink=0.6, fraction=0.07,
        pad=0.01, 
        orientation="horizontal",
        spacing='proportional', ticks=bounds
    )
    cbar.set_label("Probability of Experiencing Persistent Zone Shift", size=12,
                   fontweight="bold")
    
def plot_biome_chronogram(da, site_id, color_dict, label_dict):
    """
    da: DataArray indexed by (ensemble, year)
    site_id: String for the title
    color_dict: Dict mapping index -> hex_color (e.g., {1: '#ff0000', ...})
    label_dict: Dict mapping index -> 'Biome Name'
    """
    fig, ax = plt.subplots(figsize=(11, 8.5))

    sorted_indices = sorted(color_dict.keys())
    colors = [color_dict[i] for i in sorted_indices]
    cmap = ListedColormap(colors)
    
    boundaries = np.arange(len(sorted_indices) + 1) - 0.5
    norm = BoundaryNorm(boundaries, len(colors))
    
    da = da.assign_coords(ensemble=np.arange(1, len(da.ensemble) + 1))

    mesh = da.plot(
        x='year', 
        y='ensemble', 
        ax=ax,
        cmap=cmap, 
        norm=norm,
        add_colorbar=False 
    )

    ax.set_title(site_id, fontsize=14, pad=15)
    ax.set_xlabel(None)
    ax.set_ylabel('Ensemble Member', fontsize=14)
    ax.set_xlim(1950, 2095)
    ax.set_xticks(np.arange(1950, 2096, 10))
    ax.tick_params(axis='x', labelsize=10)
    ax.tick_params(axis='y', labelsize=6)

    legend_elements = [
        Patch(facecolor=color_dict[i], label=label_dict[i]) 
        for i in sorted_indices if i in np.unique(da)
    ]
    ax.legend(handles=legend_elements, loc='upper left', 
              bbox_to_anchor=(1, 1), frameon=False)

    plt.tight_layout()
    


def plot_prob_exceedance(das, years):
    
    fig, axes = plt.subplots(2, 2, figsize=(10, 8),
                            subplot_kw=dict(projection=ccrs.Robinson()),
                            layout="compressed")
    axes = axes.flatten()
    
    for i, da in enumerate(das):
        
        pcm = map_function(axes[i], da, f"{num_to_alpha[i+1]}) {years[i]}", cmap='viridis', vmin=0.0, vmax=1.0)
        
        axes[i].gridlines(draw_labels=False, dms=True, x_inline=False, y_inline=False,
                     alpha=0.5)
        
        axes[i].set_extent([-180, 180, -60, 89], crs=ccrs.PlateCarree())
    cbar = fig.colorbar(
        pcm, ax=axes.ravel().tolist(), shrink=0.6, fraction=0.07,
        pad=0.01, 
        orientation="horizontal",
        spacing='proportional')
    cbar.set_label("Fraction of Ensemble Exceeding 30ºC Annual Temperature", size=10,
                   fontweight="bold")
    axes[3].remove()

def plot_temp_exceedance_over_time(exceed_30_mn, q05, q95):
    
    years = np.arange(1850, 2101)
    fig = plt.figure(figsize=(10, 5))
    ax = fig.gca()
    plt.fill_between(years, q05*100, q95*100, label='5th-95th percentile',
                     facecolor=(0, 0, 0, 0.2), edgecolor='none')
    plt.plot(years, exceed_30_mn*100, label='Ensemble Mean', color='k')
    ax.grid()
    plt.ylabel('Land Area Exceeding 30ºC (%)', fontsize=11)
    ax.xaxis.set_minor_locator(plt.MultipleLocator(5))
    ax.yaxis.set_minor_locator(plt.MultipleLocator(2.5))
    ax.tick_params(axis='both', which='major', labelsize=10, direction='out')
    ax.tick_params(axis='both', which='minor', direction='out')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.3, linestyle='--', linewidth=0.5)
    ax.set_xlim(1850, 2100)
    ax.set_xlabel("Year", fontsize=11)
    
    plt.legend(frameon=False, fontsize=10, loc='upper left')
    plt.tight_layout()
    
def plot_PET_difference(pet_diff, years):

    bins = [-200, -100, -50, -25, -5, 5, 25, 50, 100, 200]
    n_colors = len(bins) - 1
    
    cmap_base = plt.cm.get_cmap('RdBu_r', n_colors)
    custom_colors = cmap_base(np.linspace(0, 1, n_colors))

    mid_idx = n_colors // 2
    custom_colors[mid_idx] = [1, 1, 1, 1] 
    cmap = mplcolors.ListedColormap(custom_colors)

    # 4. Update your BoundaryNorm
    norm = mplcolors.BoundaryNorm(bins, ncolors=cmap.N)
    
    nrows, ncols = choose_subplot_dimensions(len(years))
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 3.5 * nrows),
                        subplot_kw=dict(projection=ccrs.Robinson()),
                        layout="compressed")
    if nrows * ncols == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
        
    for i, year in enumerate(years):
        pcm = map_function(axes[i], pet_diff.sel(year=year), year, cmap=cmap, norm=norm)
        gls = axes[i].gridlines(draw_labels=True, dms=True, x_inline=False,
                          y_inline=False)
        gls.top_labels = False
        gls.right_labels = False
        
        if i%ncols > 0:
            gls.left_labels = False
        if i < (len(axes) - ncols):
            gls.bottom_labels = False
    
        gls.ylocator = FixedLocator([-60, -30, 0, 30, 60])
        gls.xlabel_style = {'size': 8}
        gls.ylabel_style = {'size': 8}
        axes[i].set_extent([-180, 180, -60, 89], crs=ccrs.PlateCarree())
    
    ticks = [-200, -100, -50, -25, 0, 25, 50, 100, 200]
    cbar = fig.colorbar(
        pcm, ax=axes.tolist(), shrink=0.6, fraction=0.07,
        pad=0.05, 
        orientation="horizontal",
        spacing='proportional', ticks=ticks
    )
    cbar.set_label("PET Difference (mm yr$^{-1}$)", size=12, fontweight="bold")
    
def plot_pet_over_time(pet_co2_glob, pet_orig_glob):

    pet_orig_glob_mn = pet_orig_glob.mean(dim='ensemble')
    pet_co2_glob_mn = pet_co2_glob.mean(dim='ensemble')
    
    pet_orig_glob_q05 = pet_orig_glob.quantile(q=0.05, dim='ensemble')
    pet_co2_glob_q05 = pet_co2_glob.quantile(q=0.05, dim='ensemble')
    
    pet_orig_glob_q95 = pet_orig_glob.quantile(q=0.95, dim='ensemble')
    pet_co2_glob_q95 = pet_co2_glob.quantile(q=0.95, dim='ensemble')
    
    years = np.arange(1850, 2101)
    fig = plt.figure(figsize=(10, 3.5))
    ax = fig.gca()
    plt.fill_between(years, pet_orig_glob_q05, pet_orig_glob_q95, alpha=0.3)
    plt.plot(years, pet_orig_glob_mn, label='Original PET')
    plt.fill_between(years, pet_co2_glob_q05, pet_co2_glob_q95, alpha=0.3)
    plt.plot(years, pet_co2_glob_mn, label='CO$_2$-Mediated PET')
    ax.grid()
    plt.ylabel('Global Annual PET (mm yr$^{-1}$)')
    plt.legend()

def get_normalized_palette(cols, levels):
    cmap = matplotlib.colors.ListedColormap(cols)
    norm = mplcolors.BoundaryNorm(boundaries=levels, ncolors=cmap.N)
    return norm, cmap

def modify_cmap(cmap_name, bounds):
    # grab the original colormap
    cmap_orig = plt.colormaps.get_cmap(cmap_name)

    # build a new colormap: first color is white, then the rest from the original
    newcolors = cmap_orig(np.linspace(0, 1, 256))
    newcolors[:50, :] = [0.9, 0.9, 0.9, 1]  # force lowest part to white
    custom_cmap = mplcolors.ListedColormap(newcolors)
    norm = mplcolors.BoundaryNorm(bounds, custom_cmap.N)
    
    return custom_cmap, norm

def plot_s2n(da, cmap, label, norm):
    figure, ax = plt.subplots(1, 1, figsize=(13, 6),
                          subplot_kw=dict(projection=ccrs.Robinson()),
                          layout="compressed")
    pcm = map_function(ax, da, None, cmap=cmap, norm=norm)
    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="horizontal")
    cbar.set_label(label, size=12, fontweight="bold")
    ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    ax.set_extent([-180, 180, -60, 89], crs=ccrs.PlateCarree())

def plot_biome_on_ax(ax, da, site_id, color_dict, label_dict, is_left_col=True, is_bottom_row=True):
    """
    Plots a single biome chronogram onto a specific Axes object.
    """
    sorted_indices = sorted(color_dict.keys())
    colors = [color_dict[i] for i in sorted_indices]
    cmap = ListedColormap(colors)
    
    boundaries = np.arange(len(sorted_indices) + 1) - 0.5
    norm = BoundaryNorm(boundaries, len(colors))

    da = da.assign_coords(ensemble=np.arange(1, len(da.ensemble) + 1))
    # Plot onto the provided 'ax'
    mesh = da.plot(
        x='year', 
        y='ensemble', 
        ax=ax,
        cmap=cmap, 
        norm=norm,
        add_colorbar=False 
    )

    ax.set_title(site_id, fontsize=8, weight='bold')
    
    # Clean up labels to avoid clutter in a panel
    ax.set_xlabel('Year')
    ax.set_ylabel('Ensemble Member' if is_left_col else None)
    
    ax.set_xlim(1950, 2095)
    ax.set_xticks(np.arange(1950, 2096, 20))
    ax.tick_params(axis='y', labelsize=6)

    # Return elements if we want to build a shared legend later
    return [Patch(facecolor=color_dict[i], label=label_dict[i]) 
            for i in sorted_indices if i in np.unique(da)]

def plot_site_grid(da_list, name_list, col_dict, label_dict):
    
    ncols = 2
    nrows = 1
    fig, axes = plt.subplots(nrows, ncols, figsize=(8, 4), sharex=True, sharey=True)
    axes_flat = axes.flatten()
    all_handles = {} 
    
    for i, da in enumerate(da_list):
        
        ax = axes_flat[i]
        is_left = i % ncols == 0
        is_bottom = i >= nrows   
        
        handles = plot_biome_on_ax(ax, da, name_list[i], col_dict, label_dict, is_left, is_bottom)
        for h in handles:
            all_handles[h.get_label()] = h
            
    fig.legend(handles=all_handles.values(), loc='center left', 
               bbox_to_anchor=(0.87, 0.8), frameon=False, title="Life Zone")
    plt.tight_layout()
    plt.subplots_adjust(right=0.85)
    
def plot_site_prob(sites, site_names, change_df):
    
    plt.figure(figsize=(10, 5))
    for i, site in enumerate(sites):
        sub = change_df[change_df.site == site]
        plt.fill_between(sub.year, sub.low_ci, sub.high_ci, alpha=0.4)
        plt.plot(sub.year, sub.mean_prob, label=site_names[i])
    plt.ylabel("Probability of Persistent Life Zone Change")
    plt.ylim(0, 1.0)
    plt.legend()
        
def plot_climate_classification(classification, mask):
    
    colors = ['#8C510A', '#35978F', '#c8a92d', '#cccccc']
    custom_cmap = ListedColormap(colors)
    
    figure, ax = plt.subplots(1, 1, figsize=(10, 5),
                          subplot_kw=dict(projection=ccrs.Robinson()),
                          layout="compressed")
    
    pcm = map_function(ax, classification, None, cmap=custom_cmap, vmin=0.0, vmax=3)
    ax.gridlines(draw_labels=False, alpha=0.5)
    ax.set_extent([-180, 180, -60, 89], crs=ccrs.PlateCarree())
    labels = {
        0: 'Drier & More Arid',
        1: 'Wetter & Less Arid',
        2: 'Wetter & More Arid',
        3: 'Other'
    }
    
    ax.contourf(
        mask.lon, mask.lat, mask,
        levels=[0.5, 1.5],
        hatches=['xxx'], 
        colors='none',
        alpha=0.0,
        transform=ccrs.PlateCarree()
    )
    patches = [mpatches.Patch(color=colors[i], label=labels[i]) for i in range(4)]
    plt.legend(handles=patches, bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
    
def plot_avoidables(classification_das, titles):
    
    colors = ["#B5B2B2", '#951B1E', "#277AC8", "#55f072"]
    custom_cmap = ListedColormap(colors)
    
    figure, axes = plt.subplots(2, 1, figsize=(10, 5),
                          subplot_kw=dict(projection=ccrs.Robinson()),
                          layout="compressed")
    axes = axes.flatten()
    for i, ax in enumerate(axes):
        map_function(ax, classification_das[i], titles[i], cmap=custom_cmap, vmin=0.0, vmax=3)
        ax.gridlines(draw_labels=False, alpha=0.5)
        ax.set_extent([-180, 180, -60, 89], crs=ccrs.PlateCarree())
    labels = {
        0: 'Stable',
        1: 'Committed',
        2: 'Avoidable',
        3: 'Unexpected'
    }
    patches = [mpatches.Patch(color=colors[i], label=labels[i]) for i in range(4)]
    plt.legend(handles=patches, bbox_to_anchor=(1.05, 1.0), loc='upper left', borderaxespad=0.)
    
    
def plot_year_of_emergence(da, cmap, mask):
    
    #cmap = plt.get_cmap('YlOrRd')
    
    figure, ax = plt.subplots(1, 1, figsize=(7, 5),
                          subplot_kw=dict(projection=ccrs.Robinson()),
                          layout="compressed")
    
    ax.add_feature(
        cfeature.NaturalEarthFeature("physical", "land", "110m", facecolor="#B2B2B2"),
        zorder=0)
    pcm = map_function(ax, da, None, cmap=cmap)
    
    ax.contourf(
        mask.lon, mask.lat, mask,
        levels=[0.5, 1.5],
        hatches=['xxx'], 
        colors='none',
        alpha=0,
        transform=ccrs.PlateCarree()
    )
    
    ax.gridlines(draw_labels=False, alpha=0.5)
    ax.set_extent([-180, 180, -60, 89], crs=ccrs.PlateCarree())
    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="horizontal")
    cbar.set_label("IQR of First Year of Persistent Change (yrs)", size=12, fontweight="bold")


def plot_first_year(da):

    figure, ax = plt.subplots(1, 1, figsize=(7, 5),
                          subplot_kw=dict(projection=ccrs.Robinson()),
                          layout="compressed")
    
    ax.add_feature(
        cfeature.NaturalEarthFeature("physical", "land", "110m", facecolor="#B2B2B2"),
        zorder=0)
    pcm = map_function(ax, da, None, cmap='Spectral_r', vmin=2000, vmax=2100)
    
    ax.gridlines(draw_labels=False, alpha=0.5)
    ax.set_extent([-180, 180, -60, 89], crs=ccrs.PlateCarree())
    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="horizontal")
    cbar.set_label("First Year Exceeding 30ºC", size=12, fontweight="bold")

def plot_classification_agreement(da):
    
    figure, ax = plt.subplots(1, 1, figsize=(7, 5),
                          subplot_kw=dict(projection=ccrs.Robinson()),
                          layout="compressed")
    
    pcm = map_function(ax, da, None, cmap='magma', vmin=0.5, vmax=1.0)
    ax.gridlines(draw_labels=False, alpha=0.5)
    ax.set_extent([-180, 180, -60, 89], crs=ccrs.PlateCarree())
    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="horizontal",
    extend='min')
    cbar.set_label("Classification Agreement", size=12, fontweight="bold")


def plot_climate_entropy(clim_entropy):
    
    figure, ax = plt.subplots(1, 1, figsize=(7, 5),
                          subplot_kw=dict(projection=ccrs.Robinson()),
                          layout="compressed")
    
    pcm = map_function(ax, clim_entropy, None, cmap='magma', vmin=0.0, vmax=1.099)
    ax.gridlines(draw_labels=False, alpha=0.5)
    ax.set_extent([-180, 180, -60, 89], crs=ccrs.PlateCarree())
    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="horizontal")
    cbar.set_label("Moisture Trend Uncertainty", size=12, fontweight="bold")
    
def plot_climate_trend(climate_trend, vmax):
    figure, ax = plt.subplots(1, 1, figsize=(7, 5),
                          subplot_kw=dict(projection=ccrs.Robinson()),
                          layout="compressed")
    
    pcm = map_function(ax, climate_trend, None, cmap='Spectral_r', vmin=0.0, vmax=vmax)
    ax.gridlines(draw_labels=False)
    ax.set_extent([-180, 180, -60, 89], crs=ccrs.PlateCarree())
    cbar = figure.colorbar(pcm, ax=ax, shrink=0.7, orientation="horizontal")
    cbar.set_label("Climate Space Change", size=12, fontweight="bold")
    

def plot_migration_speed(disp_speed):

    cmap = plt.get_cmap('plasma')
    cmap.set_over('cyan')
    cmap.set_under('black')
    figure, ax = plt.subplots(1, 1, figsize=(7, 5),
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
        cmap=cmap,
        vmin=0.5,
        vmax=100
    )
    ax.gridlines(draw_labels=False, alpha=0.5)
    ax.set_extent([-180, 180, -60, 89], crs=ccrs.PlateCarree())
    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="horizontal", extend='max')
    cbar.set_label("Required Migration Speed (km decade$^{-1}$)", size=12, fontweight="bold")
    
def scenario_land_df_graph(df_summary, zones):
    
    df_summary = df_summary[df_summary.zone_name != 'boreal desert'].copy()

    df_summary['zone_name'] = df_summary['zone_name'].replace({'polar desert': 'arctic & alpine \ndesert'})
    df_2050 = df_summary[df_summary.period.isin(['contemporary', 'mid-century'])].copy()
    df_2100 = df_summary[df_summary.period.isin(['contemporary', 'future'])].copy()
    dfs = [df_2050, df_2100]
    years = [2050, 2095]
    
    zone_names = zones.copy()
    zone_names[zone_names == 'polar desert'] = 'arctic & alpine \ndesert'

    _, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    axes = axes.flatten()
    for i, ax in enumerate(axes):
        sns.barplot(
            data=dfs[i].reset_index(drop=True),
            x='zone_name',
            y='mean',
            order=[zone for zone in zone_names if zone in df_summary['zone_name'].values],
            palette=_IPCC_PALETTE,
            ax=ax,
            legend=(i == 1),
            hue='SSP',
        )
        for bar in ax.patches:
            x = bar.get_x() + bar.get_width()/2
            y = bar.get_height()
            match = dfs[i][np.isclose(dfs[i]['mean'], y, atol=1e-5)]
            if not match.empty:
                row = match.iloc[0]
                lower = np.maximum(0, row['mean'] - row['p05'])
                upper = np.maximum(0, row['p95'] - row['mean'])
                ax.errorbar(
                    x=x, y=y, yerr=np.array([[lower], [upper]]),
                    fmt='none', ecolor='k', elinewidth=1.5, capsize=2
                )
        ax.set_ylabel("Total Land Area (km$^2$ x10$^6$)", fontsize=11)
        ax.set_xlabel(None)
        ax.set_title(f"Year {years[i]}")
        ax.tick_params(axis='both', which='major', labelsize=10, direction='out')
        ax.tick_params(axis='both', which='minor', direction='out')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(alpha=0.3, linestyle='--', linewidth=0.5)
        ax.yaxis.set_minor_locator(plt.MultipleLocator(1))
        
    plt.xticks(rotation=45, ha="right")
    axes[1].legend(
        loc='upper left',
        bbox_to_anchor=(1.02, 1.3),
        title="Scenario",
        title_fontsize=11,
        fontsize=10,
        frameon=False,
    )
    plt.subplots_adjust(
        right=0.82,   
        hspace=0.12,  
        bottom=0.18, 
    )
    
    
def scenario_land_prop_graph(prop_ssp, zones, exclude_zones):

    prop_ssp = prop_ssp[~prop_ssp['zone_name'].isin(exclude_zones)].copy()
    prop_ssp['zone_name'] = prop_ssp['zone_name'].replace({'polar desert': 'arctic & alpine \ndesert'})
    
    df_2050 = prop_ssp[prop_ssp.period == 'mid-century']
    df_2100 = prop_ssp[prop_ssp.period == 'future']
    dfs = [df_2050, df_2100]
    years = [2050, 2095]
    
    zone_names = zones.copy()
    zone_names[zone_names == 'polar desert'] = 'arctic & alpine \ndesert'

    _, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    axes = axes.flatten()
    
    for i, ax in enumerate(axes):
        
        sns.boxplot(
            data=dfs[i],
            x='zone_name',
            y='prop_change',
            hue='SSP',
            order=[zone for zone in zone_names if zone in dfs[i]['zone_name'].values],
            palette=_IPCC_PALETTE,
            ax=ax,
            fliersize=0,
            boxprops={'alpha': 0.5},
            legend=(i == 1),
        )
        
        sns.stripplot(
            data=dfs[i],
            x='zone_name',
            y='prop_change',
            hue='SSP',
            order=[zone for zone in zone_names if zone in dfs[i]['zone_name'].values],
            palette=_IPCC_PALETTE,
            ax=ax,
            dodge=True,
            alpha=0.4,
            size=3,
            legend=False,
        )
        ax.axhline(0, color='black', lw=1, linestyle='dashed')
        ax.set_ylabel('Proportion Land Area Change \n from 2000 (%)', fontsize=11)
        ax.set_xlabel(None)
        ax.set_title(f"Year {years[i]}")
        ax.tick_params(axis='both', which='major', labelsize=10, direction='out')
        ax.tick_params(axis='both', which='minor', direction='out')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(alpha=0.3, linestyle='--', linewidth=0.5)
        ax.yaxis.set_minor_locator(plt.MultipleLocator(5))

    plt.xticks(rotation=45, ha="right")
    axes[1].legend(
        loc='upper left',
        bbox_to_anchor=(1.02, 1.3),
        title="Scenario",
        title_fontsize=11,
        fontsize=10,
        frameon=False,
    )
    plt.subplots_adjust(
        right=0.82,   
        hspace=0.12,  
        bottom=0.18, 
    )
    
def plot_boundary_migration(displacement_means):
    REF = '0.45'   
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # plot data
    ax.plot(displacement_means['year'], displacement_means['mean'], c='k', 
             label='ensemble mean', lw=2)
    ax.fill_between(displacement_means['year'], displacement_means['p05'],
                     displacement_means['p95'], alpha=0.05, color='k',
                     label='5th-95th percentile')
    ax.fill_between(displacement_means['year'],
                     displacement_means['p25'],
                     displacement_means['p75'], alpha=0.3, color='k',
                     label='25th-75th percentile')

    # horizontal lines
    ax.axhline(y=1,  color=REF, lw=1, ls='dashed')
    ax.axhline(y=4,  color=REF, lw=1, ls='dashed')
    ax.axhline(y=10, color=REF, lw=1.4, ls='dashed')  
    ax.text(2055, 1.5, 'Slow species (1 km decade$^{-1}$)', fontsize=9)
    ax.text(1952, 5, 'c. 2022 white spruce migration \n (4 km decade$^{-1}$)', fontsize=9)
    ax.text(1955, 10.5, 'Fast species (10 km decade$^{-1}$)', fontsize=9)
    ax.set_xlim(1950, 2095)
    ax.set_ylim(0, 30)
    
    # labels
    ax.set_ylabel('Climate boundary\n migration speed (km decade$^{-1}$)', fontsize=11)
    ax.set_xlabel('Year', fontsize=11)
    
    # plot stuff
    ax.xaxis.set_minor_locator(plt.MultipleLocator(5))
    ax.yaxis.set_minor_locator(plt.MultipleLocator(2.5))
    ax.set_xticks([1960, 1980, 2000, 2020, 2040, 2060, 2080, 2095])
    ax.tick_params(axis='both', which='major', labelsize=10, direction='out')
    ax.tick_params(axis='both', which='minor', direction='out')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.3, linestyle='--', linewidth=0.5)
    
    # legend
    ax.legend(frameon=False, fontsize=10, loc='upper left')
    
    plt.tight_layout()
    
def plot_boundary_migration_spaghetti(migration_df, show_mean=False):
    REF = '0.45'    
    fig, ax = plt.subplots(figsize=(8, 5))

    # one line per ensemble member
    members = migration_df['ensemble'].unique()
    for i, m in enumerate(members):
        sub = migration_df[migration_df['ensemble'] == m].sort_values('year')
        ax.plot(sub['year'], sub['speed'],
                lw=1.2, alpha=0.8, color='k',
                label='ensemble members' if i == 0 else None)

    # ensemble mean on top, only if there are enough members to warrant it
    if show_mean:
        mean = migration_df.groupby('year')['speed'].mean()
        ax.plot(mean.index, mean.values, c='k', lw=2.5,
                label=f'ensemble mean (n={len(members)})')

    # horizontal reference lines 
    ax.axhline(y=1,  color=REF, lw=1, ls='dashed')
    ax.axhline(y=4,  color=REF, lw=1, ls='dashed')
    ax.axhline(y=10, color=REF, lw=1.4, ls='dashed') 
    ax.text(2055, 1.5, 'Slow species (1 km decade$^{-1}$)', fontsize=9)
    ax.text(1952, 4.4, 'c. 2022 white spruce migration \n (4 km decade$^{-1}$)', fontsize=9)
    ax.text(1955, 10.5, 'Fast species (10 km decade$^{-1}$)', fontsize=9)

    ax.set_xlim(1950, 2095)
    ax.set_ylim(0, 30)

    ax.set_ylabel('Climate boundary\n migration speed (km decade$^{-1}$)', fontsize=11)
    ax.set_xlabel('Year', fontsize=11)

    ax.xaxis.set_minor_locator(plt.MultipleLocator(5))
    ax.yaxis.set_minor_locator(plt.MultipleLocator(2.5))
    ax.set_xticks([1960, 1980, 2000, 2020, 2040, 2060, 2080, 2095])
    ax.tick_params(axis='both', which='major', labelsize=10, direction='out')
    ax.tick_params(axis='both', which='minor', direction='out')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.3, linestyle='--', linewidth=0.5)

    ax.legend(frameon=False, fontsize=10, loc='upper left')
    plt.tight_layout()
        
def plot_one_zone(ds, y1, y2, index, zone_name):
    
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
    cmap = mplcolors.ListedColormap(colors)
    bounds = [0,1,2,3,4]
    norm = mplcolors.BoundaryNorm(bounds, cmap.N)
   
    figure, ax = plt.subplots(1, 1, figsize=(5, 7),
                          subplot_kw=dict(projection=ccrs.Robinson()),
                          layout="compressed")
    map_function(ax, transition, zone_name, cmap=cmap, norm=norm)
    ax.gridlines(draw_labels=False, dms=True, x_inline=False, y_inline=False)
    ax.set_extent([-180, 180, -60, 89], crs=ccrs.PlateCarree())

    ax.legend(
        handles=legend_elements,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.2),
        ncol=3,
        fontsize=10,
        handlelength=0.75,
        handleheight=0.5,
        borderpad=0.7
    )

def plot_trend(da, label, units, cmap, vmin=None, vmax=None, mask=None,
               contour=None, hatch_color="gray"):
    plt.rcParams['hatch.color'] = hatch_color
    plt.rcParams['hatch.linewidth'] = 1     
    
    figure, ax = plt.subplots(1, 1, figsize=(7, 5),
                          subplot_kw=dict(projection=ccrs.Robinson()),
                          layout="compressed")
    pcm = map_function(ax, da, None, cmap=cmap, vmin=vmin, vmax=vmax)
    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="horizontal",
            extend='max')
    lab = f"{label} Change ({units})" if units else f"{label} Change"
    cbar.set_label(lab, size=12, fontweight="bold")
    ax.gridlines(draw_labels=False, dms=True, x_inline=False, y_inline=False)
    ax.set_extent([-180, 180, -60, 89], crs=ccrs.PlateCarree())
    if mask is not None:
        ax.contourf(
            mask.lon, mask.lat, mask,
            levels=[0.5, 1.5],
            hatches=['////'], 
            colors='none',
            alpha=0.0,
            transform=ccrs.PlateCarree()
        )

    if contour is not None:
        cs = ax.contourf(
            contour.lon, contour.lat, contour,
            levels=[0.5, 1.5],
            hatches=['////'], 
            colors='none',
            alpha=0.0,
            transform=ccrs.PlateCarree()
        )
        
def plot_prop_land_area_prob(years, mid_probs, high_probs):

    fig, ax = plt.subplots(figsize=(7, 5))
    
    ax.plot(years, mid_probs, c="#70A0CD", lw=2,
             label='Moderate (0.2–0.6) probability')
    
    ax.plot(years, high_probs, c="#C47900", lw=2,
             label='High (>0.8) probability')
    
    ax.set_xlim(2000, 2095)
    ax.set_ylim(0, 40)
    ax.set_xlabel('Year', fontsize=11)
    ax.set_ylabel('Percent Land Area\n (excluding Antarctica) (%)', fontsize=11)
    
    ax.xaxis.set_minor_locator(plt.MultipleLocator(5))
    ax.yaxis.set_minor_locator(plt.MultipleLocator(2.5))
    ax.tick_params(axis='both', which='major', labelsize=10, direction='out')
    ax.tick_params(axis='both', which='minor', direction='out')
    ax.set_xticks([2000, 2020, 2040, 2060, 2080, 2095])
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    ax.grid(alpha=0.3, linestyle='--', linewidth=0.5)
    
    ax.legend(frameon=False, fontsize=10, loc='upper left')
    plt.tight_layout()
    
    
def create_legend(collapsed_zones, collapsed_cols, ncols):
    
    collapsed_zones[collapsed_zones == 'polar desert'] = 'arctic & alpine desert'
    life_zones = [(f"{z}", c) for z, c in zip(list(collapsed_zones), list(collapsed_cols))]
    nrows = -(-len(life_zones) // ncols)
    
    swatch_size = 0.22   # square swatch size in inches
    row_h = 0.23         # vertical spacing between rows
    col_w = 2.5          # width per column in inches
    left_pad = 0.1       # left margin
    
    fig_w = ncols * col_w
    fig_h = nrows * row_h + 0.3
    
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.axis("off")
    
    # "Life Zone" header
    ax.text(0.05, fig_h - 0.01, "Life Zone",
            fontsize=12,  fontweight="bold", va="top")
    
    for i, (name, color) in enumerate(life_zones):
        col = i // nrows
        row = i % nrows
    
        x = col * col_w + left_pad
        y = fig_h - 0.35 - row * row_h  # top-down
    
        # Square swatch
        rect = mpatches.FancyBboxPatch(
            (x, y - swatch_size / 2), swatch_size, swatch_size,
            boxstyle="square,pad=0",
            facecolor=color, edgecolor="black", linewidth=0.4
        )
        ax.add_patch(rect)
    
        # Label to the right
        ax.text(x + swatch_size + 0.08, y,
                name, va="center", ha="left",
                fontsize=9)
                
def plot_avoidable_bargraph(df):
    
    df = df[df.zone != 'boreal desert'].copy() 
    
    ssps = df['SSP'].unique()
    zones = df['zone'].unique()
    n_zones = len(zones)
    n_ssps = len(ssps)
    bar_width = 0.8 / n_ssps
    x = np.arange(n_zones)
    
    fig, ax = plt.subplots(figsize=(12, 5))
    
    for i, ssp in enumerate(ssps):
        subset = df[df['SSP'] == ssp]
        subset = subset.set_index('zone').reindex(zones)
        offset = (i - n_ssps / 2 + 0.5) * bar_width
        ax.bar(x + offset, subset['perc_avoidable'], width=bar_width,
               color=_IPCC_PALETTE.get(ssp, '#888'), label=ssp, zorder=3)
    
    ax.xaxis.set_minor_locator(plt.MultipleLocator(5))
    ax.yaxis.set_minor_locator(plt.MultipleLocator(2.5))
    ax.set_xticks(x)
    ax.set_xticklabels(zones, rotation=30, ha='right', fontsize=10)
    ax.tick_params(axis='both', which='major', labelsize=10, direction='out')
    ax.tick_params(axis='both', which='minor', direction='out')
    ax.set_ylabel('Avoidable area (%)', fontsize=11)
    #ax.set_ylim(0, 100)
    ax.yaxis.grid(alpha=0.3, linestyle='--', linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    legend_patches = [mpatches.Patch(color=_IPCC_PALETTE.get(s, '#888'), label=s) for s in ssps]
    ax.legend(handles=legend_patches, frameon=False, fontsize=10, loc='upper left')
    plt.tight_layout()
    
    
def plot_avoidance_combined(classification_da, df, title=""):
    
    colors = [
        "#B5B2B2",  # 0: stable
        "#951B1E",  # 1: ssp3_only   
        "#f39c12",  # 2: ssp23_only  
        "#277AC8",  # 3: ssp126 and others
        "#d6eaf8",  # 4: other
    ]
    custom_cmap = ListedColormap(colors)
    
    fig = plt.figure(figsize=(12, 11), layout="compressed")
    ax_map = fig.add_subplot(2, 1, 1, projection=ccrs.Robinson())
    
    plot_avoidables_3way(classification_da, title, ax_map, custom_cmap)
    ax_map.set_title("a)", loc="left", fontweight="bold", fontsize=14)
    
    labels = {
        0: 'stable',
        1: 'avoidable with moderate mitigation:\n shifts under SSP3-7.0 only',
        2: 'avoidable only with strong mitigation:\n shifts under SSP2-4.5 and SSP3-7.0',
        3: 'committed: shifts under all scenarios\n (SSP1-2.6, SSP2-4.5, SSP3-7.0)',
        4: 'other',
    }
    patches = [mpatches.Patch(color=colors[i], label=labels[i]) for i in [3, 2, 1, 0, 4]]
    
    fig.legend(handles=patches, bbox_to_anchor=(1.0, 0.5),
                loc='center left', borderaxespad=0., frameon=True)
    
    ax_bar = fig.add_subplot(2, 1, 2)
    plot_avoidance_bars(df, ax_bar)
    ax_bar.set_title("b)", loc="left", fontweight="bold", fontsize=14)
    
def plot_avoidables_3way(classification_da, title, ax, cmap):
    
    map_function(ax, classification_da, title, cmap=cmap, vmin=-0.5, vmax=4.5)
    ax.gridlines(draw_labels=False, alpha=0.5)
    ax.set_extent([-180, 180, -60, 89], crs=ccrs.PlateCarree())

def plot_avoidance_bars(df, ax):
    
    df = df[df.zone != 'boreal desert']
    df['zone'] = df['zone'].replace({'polar desert': 'arctic & alpine \ndesert'})

    colors = ["#277AC8", "#f39c12", "#951B1E"]
    
    x = np.arange(len(df))
    width = 0.7
    ax.bar(x, df['perc_comitted'], width, label='SSP1-2.6', color=colors[0])
    ax.bar(x, df['perc_ssp23'], width, label='SSP2-4.5', color=colors[1], bottom=df['perc_comitted'])
    ax.bar(x, df['perc_ssp3'], width, label='SSP3-7.0', color=colors[2], bottom=(df['perc_comitted'] + df['perc_ssp23']))

    # offset = -4
    # for i, (v1, v2, v3) in enumerate(zip(df['perc_comitted'], df['perc_ssp23'], df['perc_ssp3'])):
    #     if v1 >= min_pct:
    #         ax.text(x[i], v1 + offset, f'{v1:.0f}%', ha='center', va='bottom', fontsize=8, color='white', fontweight='bold')
    #     if v2 >= min_pct:
    #         ax.text(x[i], v1 + v2 + offset, f'{(v1 + v2):.0f}%', ha='center', va='bottom', fontsize=8, color='white', fontweight='bold')
    #     if v3 >= min_pct:
    #         ax.text(x[i], v1 + v2 + v3 + offset, f'{(v1 + v2 + v3):.0f}%', ha='center', va='bottom', fontsize=8, color='white', fontweight='bold')
    
    ax.set_xticks(x)
    ax.set_xticklabels(df['zone'], rotation=45, ha='right')
    ax.set_ylabel('Proportion of Zonal Land Area (%)', fontsize=11)
    ax.set_ylim(0, 100)
    ax.xaxis.set_minor_locator(plt.MultipleLocator(5))
    ax.yaxis.set_minor_locator(plt.MultipleLocator(2.5))
    ax.tick_params(axis='both', which='major', labelsize=10, direction='out')
    ax.tick_params(axis='both', which='minor', direction='out')

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.3, linestyle='--', linewidth=0.5)
    

def plot_dominant_driver(dominant, margin=None):
    """
    dominant : xr.DataArray of 0/1/2 (temperature/precipitation/aridity), NaN elsewhere
    land_mask: boolean DataArray, True on land cells to show
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 8),
                            subplot_kw=dict(projection=ccrs.Robinson()),
                            layout='compressed')
    # intuitive, colorblind-reasonable palette
    colors = [
        "#C0392B",  # 0: temperature  (warm red)
        "#2980B9",  # 1: precipitation (blue)
        "#D4A017",  # 2: aridity      (ochre)
    ]
    cmap = ListedColormap(colors)

    map_function(ax, dominant, None, cmap)
    ax.gridlines(draw_labels=False, dms=True, x_inline=False, y_inline=False,
                    alpha=0.5)

    labels = {0: "Temperature", 1: "Precipitation", 2: "Aridity"}
    patches = [mpatches.Patch(color=colors[i], label=labels[i]) for i in [0, 1, 2]]
    ax.legend(
        handles=patches, loc="lower right", frameon=True,
        fontsize=10, bbox_to_anchor=(1.2, 0.4),
    )
    ax.set_extent([-180, 180, -60, 89], crs=ccrs.PlateCarree())
    
    THRESH = 0.1   # tune based on the percentiles above

    if margin is not None:
        ax.contourf(
            margin.lon, margin.lat, margin,
            levels=[0.5, 1.5],
            hatches=['////'], 
            colors='none',
            alpha=0.0,
            transform=ccrs.PlateCarree()
        )
        
def plot_sig_fraction(years, results, alpha=0.05):
    fig, ax = plt.subplots(figsize=(8, 4))
    
    ax.plot(years, results, c="k", lw=2,
            label=f"significant difference (p < {alpha})")
    ax.axhline(100 * alpha, color="#951b1e", lw=1, ls="--")
    ax.text(1962, 100 * alpha + 0.6,
            f"expected by chance under H$_0$ ({100*alpha:.0f}%)",
            fontsize=9, color="#951b1e")
    
    ax.set_xlim(years[0], years[-1])
    ax.set_ylim(0, max(12, 1.2 * np.max(results)))
    ax.set_xlabel("Year", fontsize=11)
    ax.set_ylabel("Land area with significant\ndifference between subsets (%)",
                  fontsize=11)
    
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.3, ls="--", lw=0.5)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()

def plot_split_diff(obs_stat, null_stats):

    years = obs_stat.year.values
    obs = obs_stat.values 
    
    p5, p50, p95 = np.percentile(null_stats, [5, 50, 95], axis=0)
    p_max = null_stats.max(axis=0)
    
    fig, ax = plt.subplots(figsize=(8, 4.5))
    
    ax.fill_between(years, p5, p95, color='k', alpha=0.15,
                    label='random splits (5th-95th percentile)')
    ax.plot(years, p50, color='k', lw=1, ls='--', alpha=0.6,
            label='random splits (median)')
    ax.plot(years, obs, color='#951b1e', lw=2.5,
            label='actual difference (observed)')
    
    ax.set_xlim(years[0], years[-1])
    ax.set_ylim(0, None)
    ax.set_xlabel('Year', fontsize=11)
    ax.set_ylabel('Mean absolute difference in\npersistent shift probability', fontsize=11)
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.3, ls='--', lw=0.5)
    ax.legend(frameon=False, fontsize=9, loc='upper left')
    fig.tight_layout()
    
def plot_split_diff_map(diff_obs, null):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4),
                             subplot_kw={'projection': ccrs.Robinson()})
    for ax, d, t in zip(axes,
                        [diff_obs, null],
                        ['observed (biomass burning split)', 'one random split']):
        pcm = map_function(ax, d, t, cmap='RdBu_r', vmin=-0.5, vmax=0.5)
        ax.gridlines(draw_labels=False, dms=True, x_inline=False, y_inline=False)
        ax.set_extent([-180, 180, -60, 89], crs=ccrs.PlateCarree())
        
def plot_boundary_migration_compare(df_smoothed, df_standard):
    
    
    REF = '0.45' # medium grey   
    SMOOTHED = '#1b7837'   # green
    STANDARD = '#762a83'   # purple 
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # plot data
    ax.plot(df_smoothed['year'], df_smoothed['mean'],
             label='smoothed (mean)', lw=2, c=SMOOTHED)
    ax.fill_between(df_smoothed['year'], df_smoothed['p05'],
                     df_smoothed['p95'], alpha=0.15, color=SMOOTHED,
                     label='smoothed (5th-95th percentile)')
    ax.plot(df_standard['year'], df_standard['mean'],
             label='standard (mean)', lw=2, c=STANDARD)
    ax.fill_between(df_standard['year'], df_standard['p05'],
                     df_standard['p95'], alpha=0.15, color=STANDARD,
                     label='standard (5th-95th percentile)')

    # horizontal lines
    ax.axhline(y=1,  color=REF, lw=1, ls='dashed')
    ax.axhline(y=4,  color=REF, lw=1, ls='dashed')
    ax.axhline(y=10, color=REF, lw=1.4, ls='dashed')  
    ax.text(2055, 1.5, 'Slow species (1 km decade$^{-1}$)', fontsize=9)
    ax.text(1952, 5, 'c. 2022 white spruce migration \n (4 km decade$^{-1}$)', fontsize=9)
    ax.text(1955, 10.5, 'Fast species (10 km decade$^{-1}$)', fontsize=9)
    ax.set_xlim(1950, 2095)
    ax.set_ylim(0, 30)
    
    # labels
    ax.set_ylabel('Climate boundary\n migration speed (km decade$^{-1}$)', fontsize=11)
    ax.set_xlabel('Year', fontsize=11)
    
    # plot stuff
    ax.xaxis.set_minor_locator(plt.MultipleLocator(5))
    ax.yaxis.set_minor_locator(plt.MultipleLocator(2.5))
    ax.set_xticks([1960, 1980, 2000, 2020, 2040, 2060, 2080, 2095])
    ax.tick_params(axis='both', which='major', labelsize=10, direction='out')
    ax.tick_params(axis='both', which='minor', direction='out')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.3, linestyle='--', linewidth=0.5)
    
    # legend
    ax.legend(frameon=False, fontsize=10, loc='upper left')
    
    plt.tight_layout()
"""Functions for general analysis"""

import numpy as np
import xarray as xr
import pandas as pd
from scipy.stats import linregress
from collections import Counter
from scipy.spatial import cKDTree
from scipy.stats import entropy, mode
from scipy import stats

import holdridge_life_zones.config as config

def slope_pval(y: np.ndarray, t: np.ndarray) -> tuple[float, float]:
    """Calculate slope and p-values for an input y and time

    Args:
        y (np.ndarray): 1D array of dependent variable values (e.g., temperature) 
            corresponding to the time dimension.
        t (_type_): 1D array of independent variable values (e.g., years).

    Returns:
        tuple[float, float]: A tuple containing (slope, p_value).
            Returns (np.nan, np.nan) if there are fewer than 3 valid data points.
    """
    mask = np.isfinite(y)
    if np.sum(mask) < 3:
        return np.nan, np.nan
    slope, _, _, pval, _ = linregress(t[mask], y[mask])
    return slope, pval


def compute_slope_and_pval(da: xr.DataArray, time_vals: xr.DataArray) -> tuple[xr.DataArray, xr.DataArray]:
    """Calculates slope and p-value for an input data array

    Args:
        da (xr.DataArray): data array
        time_vals (xr.DataArray): time values 

    Returns:
        tuple[xr.DataArray, xr.DataArray]: slope and p-values
    """
    
    # apply the slope_pval function
    slope_p = xr.apply_ufunc(
        slope_pval,
        da,
        time_vals,
        input_core_dims=[["year"], ["year"]],
        output_core_dims=[[], []],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float, float]
    )

    # unpack the result
    slope, pval = slope_p
    return slope, pval

def calculate_climate_slopes_pvals(ens_dat: xr.Dataset, transform: bool=True,
                                   temp_var='biotemperature') -> tuple[xr.Dataset, xr.Dataset]:
    """Calculate climate slopes and p-values for an ensemble member

    Args:
        ens_dat (xr.Dataset): input dataset
        transform (bool, optional): whether or not to log-transform the data. Defaults to True.

    Returns:
        tuple[xr.Dataset, xr.Dataset]: slopes, pvalues
    """
    
    if transform:
        T_da = np.log2(xr.where(ens_dat[temp_var] >= 0.75, ens_dat[temp_var], 0.75))
        P_da = np.log2(xr.where(ens_dat.precipitation >= 31.25, ens_dat.precipitation, 31.25))
        A_da = np.log2(xr.where(ens_dat.pet_ratio >= 0.0625, ens_dat.pet_ratio, 0.0625))
    else:
        T_da = ens_dat[temp_var]
        P_da = ens_dat.precipitation
        A_da = ens_dat.pet_ratio
    
    ds = xr.Dataset({
        "temperature": T_da,
        "precipitation": P_da,
        "aridity": A_da
    }).stack(z=("lat", "lon"))

    time_vals = ds.year

    slope_T, pval_T = compute_slope_and_pval(ds.temperature, time_vals)
    slope_T = slope_T.unstack('z')
    pval_T = pval_T.unstack('z')

    slope_P, pval_P = compute_slope_and_pval(ds.precipitation, time_vals)
    slope_P = slope_P.unstack('z')
    pval_P = pval_P.unstack('z')

    slope_A, pval_A = compute_slope_and_pval(ds.aridity, time_vals)
    slope_A = slope_A.unstack('z')
    pval_A = pval_A.unstack('z')

    slope_ds = xr.Dataset({
        "temperature": slope_T,
        "precipitation": slope_P,
        "aridity": slope_A
    })
    pval_ds = xr.Dataset({
        "temperature": pval_T,
        "precipitation": pval_P,
        "aridity": pval_A
    })

    slope_ds = slope_ds.where(ens_dat.landfrac > 0.0)
    pval_ds = pval_ds.where(ens_dat.landfrac > 0.0)

    return slope_ds, pval_ds


def get_climate_trends(ens_dat: xr.Dataset, temp_var='biotemperature') -> xr.Dataset:
    """Get climate, slopes, rate, and trends for a single ensemble member

    Args:
        ens_dat (xr.Dataset): input climate datset

    Returns:
        xr.Dataset: output dataset
    """
    
    slope_ds_T, pval_ds_T = calculate_climate_slopes_pvals(ens_dat, temp_var=temp_var)
    slope_ds, pval_ds = calculate_climate_slopes_pvals(ens_dat, transform=False,
                                                       temp_var=temp_var)

    rate = np.sqrt(slope_ds_T['temperature']**2 + slope_ds_T['precipitation']**2 + slope_ds_T['aridity']**2)
    climate_trend = rate*(len(ens_dat.year))

    T_frac = (slope_ds_T['temperature']**2) / (rate**2)
    P_frac = (slope_ds_T['precipitation']**2) / (rate**2)
    A_frac = (slope_ds_T['aridity']**2) / (rate**2)

    trends_ds = xr.Dataset({
        "T_dir": slope_ds_T['temperature'] / rate,
        "P_dir": slope_ds_T['precipitation'] / rate,
        "A_dir": slope_ds_T['aridity'] / rate,
        "T_frac": T_frac,
        "P_frac": P_frac,
        "A_frac": A_frac,
        'climate_rate': rate,
        'climate_trend': climate_trend
    })
    
    # rename variables dynamically to prevent collisions when merging
    slope_ds = slope_ds.rename({v: f"slope_{v}" for v in slope_ds.data_vars})
    pval_ds = pval_ds.rename({v: f"pval_{v}" for v in pval_ds.data_vars})
    
    slope_ds_T = slope_ds_T.rename({v: f"slope_{v}_T" for v in slope_ds_T.data_vars})
    pval_ds_T = pval_ds_T.rename({v: f"pval_{v}_T" for v in pval_ds_T.data_vars})
    
    combined_ds = xr.merge([slope_ds, pval_ds, slope_ds_T, pval_ds_T, trends_ds],
                           compat='no_conflicts')
    
    return combined_ds.drop_vars('time')


def sum_land_area(hlz_ds: xr.Dataset, variable: str, holdridge_zones: list[str]) -> xr.Dataset:
    """Sum up total land area per life zone for an input dataset

    Args:
        hlz_ds (str): input dataset
        variable (str): variable name
        holdridge_zones (list[str]): life zone names

    Returns:
        xr.Dataset: output dataset
    """
    
    dat = []
    for i, _ in enumerate(holdridge_zones):
        sub = xr.where(hlz_ds[variable] == i, 1, 0)
        land_area = sub*hlz_ds['land_area'].where(hlz_ds.lat > -60)
        land_sum = land_area.sum(dim=['lat', 'lon']).to_dataset(name='zone_area')
        dat.append(land_sum)
    land_zones = xr.concat(dat, dim='zone_name')
    land_zones = land_zones.assign_coords(zone_name=("zone_name", holdridge_zones))

    return land_zones


def get_land_area_df(
        ds: xr.Dataset,
        year_map: dict[str, int] | None = None
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Grab specific years of a land area dataset and summarize across zones and periods

    Args:
        ds (xr.Dataset): land area dataset
        year_map (dict[str, int] | None, optional): mapping of period to specific year.
        Defaults to None.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: tuple of the full dataset across ensembles and 
        the summary
    """
    
    if year_map is None:
        year_map = {
            'historical': 1855,
            'contemporary': 2000,
            'mid-century': 2050,
            'future': 2095
        }
    
    def extract_year_data(period_name, year_val):
        return (
            ds.sel(year=year_val)['zone_area']
            .to_dataframe()
            .reset_index()
            .assign(year=year_val, period=period_name)
        )
    
    land_area_df = pd.concat([
        extract_year_data(name, year) for name, year in year_map.items()
        ])

    land_area_df['zone_area_km6'] = land_area_df['zone_area'] / 1e6
    
    land_area_means = land_area_df.groupby(['zone_name', 'period'])['zone_area_km6'].agg(
        mean='mean',
        std='std',
        p05=lambda x: x.quantile(0.05),
        p95=lambda x: x.quantile(0.95),
    ).reset_index()
    
    return land_area_df, land_area_means


def calculate_land_area_diffs(land_area_df: pd.DataFrame) -> pd.DataFrame:
    """Calculate land area differences and proportions across an ensemble

    Args:
        land_area_df (pd.DataFrame): input pandas dataframe

    Returns:
        pd.DataFrame: output pandas dataframe
    """
    
    df_pivot = land_area_df.pivot(
        index=['zone_name', 'ensemble'],
        columns='period', 
        values='zone_area_km6'
    )
    df_diff = df_pivot.reset_index()
    df_diff['diff_future'] = df_diff['future'] - df_diff['contemporary']
    df_diff['diff_midcentury'] = df_diff['mid-century'] - df_diff['contemporary']
    
    df_diff['prop_future'] = df_diff['diff_future']/df_diff['contemporary']*100.0
    df_diff['prop_midcentury'] = df_diff['diff_midcentury']/df_diff['contemporary']*100.0

    noise = df_diff.groupby('zone_name')['contemporary'].std()
    df_diff['baseline_std'] = df_diff['zone_name'].map(noise)
    df_diff['std_midcentury'] = df_diff['prop_midcentury'] / df_diff['baseline_std']
    df_diff['std_future'] = df_diff['prop_future']  / df_diff['baseline_std']

    return df_diff

def get_transition_matrix(ds: xr.Dataset, variable: str, tstart: int, tend: int) -> pd.DataFrame:
    """Calculates a transition matrix for an input HLZ dataset from a start year to an end year

    Args:
        ds (xr.Dataset): input dataset
        variable (str): variable name of HLZ classification
        tstart (int): start year
        tend (int): end year

    Returns:
        pd.DataFrame: transition matrix
    """
    
    ds = ds.where(ds.lat > -60.0)
    ds_start = (ds.sel(year=tstart)[variable])
    ds_end = (ds.sel(year=tend)[variable])
    ds_land_area = ds.land_area
    
    all_transitions = []
    ensembles = ds.ensemble.values
    for ens in ensembles:
        zstart = ds_start.sel(ensemble=ens).stack(grid=("lat", "lon")).values
        zend = ds_end.sel(ensemble=ens).stack(grid=("lat", "lon")).values
        land_area = ds_land_area.stack(grid=("lat", "lon")).values
        
        mask = np.isfinite(zstart) & np.isfinite(zend)
        from_zones = zstart[mask].astype(int)
        to_zones = zend[mask].astype(int)
        area_weight = land_area[mask].astype(float)
        
        df = pd.DataFrame({"source": from_zones, "target": to_zones, "weight": area_weight})
        counts = df.groupby(["source", "target"], as_index=False).agg(
            value=("source", "size"),          # raw count
            value_weighted=("weight", "sum")   # area-weighted sum
        )
        counts['ensemble'] = ens
        all_transitions.append(counts)
        
    df_trans = pd.concat(all_transitions)
    
    df_trans["total_from_source"] = df_trans.groupby(["ensemble", "source"])["value"].transform("sum")
    df_trans["prob"] = df_trans["value"] / df_trans["total_from_source"]
    
    df_trans["total_from_source_weighted"] = df_trans.groupby(["ensemble", "source"])["value_weighted"].transform("sum")
    df_trans["prob_weighted"] = df_trans["value_weighted"] / df_trans["total_from_source_weighted"]
    
    return df_trans

def get_transition_summary(df: pd.DataFrame, holdridge_zones: list[str]) -> pd.DataFrame:
    """Calculates summary statistics for transition matrices across an ensemble

    Args:
        df (pd.DataFrame): input transition matrix
        holdridge_zones (list[str]): list of holdridge zones names

    Returns:
        pd.DataFrame: output dataframe
    """
    
    zone_dict = {}
    for i, zone in enumerate(holdridge_zones):
        zone_dict[i] = zone
        
    summary = (
        df
        .groupby(["source", "target"])
         .agg(
            mean_prob=("prob", "mean"),
            std_prob=("prob", "std"),
            mean_prob_weighted=("prob_weighted", "mean"),
            std_prob_weighted=("prob_weighted", "std"),
            n_nonzero=("prob_weighted", lambda x: (x > 0).sum()),
            mean_area=("value_weighted", "mean"),
            std_area=("value_weighted", "std")
        )
        .reset_index()
    )
    
    summary["source_label"] = summary["source"].map(zone_dict)
    summary["target_label"] = summary["target"].map(zone_dict)

    return summary

def rle_int(arr):
    """Run length encode a 1D integer array with NaNs allowed."""
    isnan = np.isnan(arr)
    safe = np.where(isnan, -999999999, arr)

    change = np.concatenate([[True], safe[1:] != safe[:-1]])
    starts = np.where(change)[0]
    ends   = np.append(starts[1:], arr.size)
    lengths = ends - starts

    values = safe[starts]
    values = np.where(values == -999999999, np.nan, values)

    return values, lengths, starts

def last_persistent_zone_metrics(da, min_years=10):
    """
    da dims: ('year','lat','lon')
    integer zone IDs (or NaNs)
    
    Returns:
      zone_final(lat,lon)     -> final persistent zone ID
      year_persist(lat,lon)   -> first year of final persistent run
      n_changes(lat,lon)      -> number of transitions before that run
    """

    years = da['year'].values
    lat = da['lat']
    lon = da['lon']

    final_zone  = np.full((len(lat), len(lon)), np.nan)
    first_year  = np.full((len(lat), len(lon)), np.nan)
    n_changes   = np.full((len(lat), len(lon)), np.nan)

    arr = da.values  # (year, lat, lon)

    for i in range(len(lat)):
        for j in range(len(lon)):
            series = arr[:, i, j]

            if np.all(np.isnan(series)):
                continue

            vals, lens, starts = rle_int(series)

            # indices of runs that meet persistence requirement
            persistence_mask = lens > min_years
            idxs = np.where(persistence_mask)[0]

            if idxs.size == 0:
                continue
                # never stabilizes
            
            # final persistence
            final_idx = idxs[-1]

            # metrics
            final_zone[i, j] = vals[final_idx]
            first_year[i, j] = years[ starts[final_idx] ]
            n_changes[i, j]  = np.sum(idxs < final_idx)  # number of zone shifts before final run

    return (
        xr.DataArray(final_zone, coords={'lat': lat, 'lon': lon}, dims=('lat','lon')),
        xr.DataArray(first_year, coords={'lat': lat, 'lon': lon}, dims=('lat','lon')),
        xr.DataArray(n_changes, coords={'lat': lat, 'lon': lon}, dims=('lat','lon')),
    )

def last_persistent_point_ens(da_point, min_years=10):
    """
    da_point dims: ('ensemble', 'year')
    returns: 3 DataArrays indexed by ('ensemble')
    """
    ens_coords = da_point['ensemble']
    years = da_point['year'].values
    num_ens = len(ens_coords)

    # Initialize output arrays
    final_zone = np.full(num_ens, np.nan)
    first_year = np.full(num_ens, np.nan)
    n_changes  = np.full(num_ens, np.nan)

    # Extract raw values once for speed
    arr = da_point.values # shape: (ensemble, year)

    for e in range(num_ens):
        series = arr[:, e]
        
        if np.all(np.isnan(series)):
            continue

        # Use your existing RLE function
        vals, lens, starts = rle_int(series)

        # Identify runs meeting the threshold
        persistence_mask = lens > min_years
        idxs = np.where(persistence_mask)[0]

        if idxs.size > 0:
            final_idx = idxs[-1]
            
            final_zone[e] = vals[final_idx]
            first_year[e] = years[starts[final_idx]]
            n_changes[e]  = np.sum(idxs < final_idx)

    # Wrap in xarray for convenience
    return (
        xr.DataArray(final_zone, coords={'ensemble': ens_coords}, dims=('ensemble'), name='final_zone'),
        xr.DataArray(first_year, coords={'ensemble': ens_coords}, dims=('ensemble'), name='year_persist'),
        xr.DataArray(n_changes,  coords={'ensemble': ens_coords}, dims=('ensemble'), name='n_changes')
    )

def last_persistent_metrics_ens(da, min_years=10):
    """
    da dims: ('ensemble','year','lat','lon')
    returns: ('ensemble','lat','lon')
    """
    ens = da.sizes['ensemble']
    lat = da.sizes['lat']
    lon = da.sizes['lon']

    final_zone = np.full((ens, lat, lon), np.nan)
    first_year = np.full((ens, lat, lon), np.nan)
    n_changes = np.full((ens, lat, lon), np.nan)
    for e in range(ens):
        final_zone[e], first_year[e], n_changes[e] = last_persistent_zone_metrics(da.isel(ensemble=e), min_years=min_years)


    final_zone_da =  xr.DataArray(final_zone,
                                  coords={'ensemble': da.coords['ensemble'],
                                          'lat': da.coords['lat'],
                                          'lon': da.coords['lon']},
                                  dims=('ensemble','lat','lon')
                                 )
    first_year_da =  xr.DataArray(first_year,
                              coords={'ensemble': da.coords['ensemble'],
                                      'lat': da.coords['lat'],
                                      'lon': da.coords['lon']},
                              dims=('ensemble','lat','lon')
                             )
    n_changes_da =  xr.DataArray(n_changes,
                                  coords={'ensemble': da.coords['ensemble'],
                                          'lat': da.coords['lat'],
                                          'lon': da.coords['lon']},
                                  dims=('ensemble','lat','lon')
                                 )
    return final_zone_da, first_year_da, n_changes_da

def get_baseline_changes(ds: xr.Dataset, var: str, start_year: int, end_year: int,
                         min_years: int) -> xr.Dataset:
    """Calculates 'baseline' number of persistent HLZ shifts per gridcell across an ensemble

    Args:
        ds (xr.Dataset): input dataset
        var (str): variable name
        start_year (int): start year
        end_year (int): end year
        min_years (int): minimum number of years to count as 'persistent'

    Returns:
        xr.Dataset: output dataset
    """
    
    baseline_da = ds[var].sel(year=slice(start_year, end_year))
    
    final_zone, first_year, n_changes = last_persistent_metrics_ens(baseline_da, min_years=min_years)
    
    n_changes_ds = n_changes.to_dataset(name='num_changes')
    first_year_ds = first_year.to_dataset(name='first_year')
    final_zone_ds = final_zone.to_dataset(name='final_zone')
    
    return final_zone_ds, first_year_ds, n_changes_ds

def get_number_of_persistent_changes(ds, var, start_year, min_years, years):
    n_changes_list = []
    first_year_list = []
    final_zone_list = []
    for year in years:
        transient_da = ds[var].sel(year=slice(start_year, year))
        
        final_zone, first_year, n_changes = last_persistent_metrics_ens(transient_da, min_years=min_years)
        
        final_zone['year'] = year
        first_year['year'] = year
        n_changes['year'] = year
        
        n_changes_list.append(n_changes)
        first_year_list.append(first_year)
        final_zone_list.append(final_zone)
    
    nchanges = xr.concat(n_changes_list, dim='year').to_dataset(name='num_changes')
    first_year_ds = xr.concat(first_year_list, dim='year').to_dataset(name='first_year')
    final_zone_ds = xr.concat(final_zone_list, dim='year').to_dataset(name='final_zone')
    
    return final_zone_ds, first_year_ds, nchanges

def get_climate_ensemble_trends(lens_clim, start_year=2000, end_year=2099,
                                temp_var='biotemperature'):
    ensembles = lens_clim.ensemble.values
    trend_dat = []
    for ens in ensembles:
        sub = lens_clim.sel(ensemble=ens).sel(year=slice(start_year, end_year))
        trend_dat.append(get_climate_trends(sub, temp_var=temp_var))
    return xr.concat(trend_dat, dim='ensemble')

def get_perc_land_area(da, zone, land_area, landfrac, year, type='equals'):

    da_sub = da.sel(year=year)

    land_weight = land_area.where(landfrac > 0)
    land_weight = land_weight.where(land_weight.lat > -60.0)
    total_area = land_weight.sum()

    if type == 'equals':
        zone_mask = da_sub == zone
    elif type == 'gt':
        zone_mask = da_sub > zone
    elif type == 'lt':
        zone_mask = da_sub < zone
        
    dat = zone_mask*land_weight
    prop_dat = dat.sum(dim=['lat', 'lon'])/total_area

    return prop_dat


def get_perc_land_change(da, land_area, landfrac, y1, y2):

    da1 = da.sel(year=y1)
    da2 = da.sel(year=y2)

    land_weight = land_area.where(landfrac > 0)
    land_weight = land_weight.where(land_weight.lat > -60.0)
    total_area = land_weight.sum()

    changed = da1 != da2
    dat = changed*land_weight
    prop_dat = dat.sum(dim=['lat', 'lon'])/total_area

    return prop_dat


def mode_and_confidence(values):
    """Return the mode and its confidence (fraction of total)."""
    values = values[~np.isnan(values)].astype(int)
    if len(values) == 0:
        return np.nan, np.nan
    mode_val, count = Counter(values).most_common(1)[0]
    confidence = count / len(values)
    return float(mode_val), float(confidence)

def get_yearly_mode_and_confidence(da):
    mode_int, confidence = xr.apply_ufunc(
        mode_and_confidence,
        da.chunk(dict(year=-1)),
        input_core_dims=[["year"]],
        output_core_dims=[[], []],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float, float]
    )
    
    ensemble_summary = xr.Dataset({
        "mode_zone": mode_int,
        "confidence": confidence
    })
    
    return ensemble_summary

def get_mode_and_confidence(da):
    da_chunked = da.chunk({'ensemble': -1, 'year': 10, 'lat': 48, 'lon': 72})
    mode_int, confidence = xr.apply_ufunc(
        mode_and_confidence,
        da_chunked.chunk(dict(ensemble=-1)),
        input_core_dims=[["ensemble"]],
        output_core_dims=[[], []],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float, float]
    )
    
    ensemble_summary = xr.Dataset({
        "mode_zone": mode_int,
        "confidence": confidence
    })
    
    return ensemble_summary


def majority_fraction(x):
    """x is 1D array of zones for all ensemble members at one gridcell"""
    vals, counts = np.unique(x[~np.isnan(x)], return_counts=True)
    if len(counts) == 0:
        return np.nan
    return counts.max() / counts.sum()


def last_change_year(series, yrs):
    final = series[-1]
    for k in range(1, len(series)):
        if series[k] == final:
            return float(yrs[k])
    return np.nan  # never equals final?

def first_change_year(series, yrs):
    base = series[0]
    for k in range(1, len(series)):
        if series[k] != base:
            return float(yrs[k])
    return np.nan  # never changes

def get_year_change(ds, y1, y2, variable):

    zwin = ds.sel(year=slice(y1, y2))[variable]
    years = np.unique(zwin.year)
    
    t_first = xr.apply_ufunc(
        first_change_year, zwin, years,
        input_core_dims=[['year'], ['year']],
        output_dtypes=[float],
        vectorize=True, dask='parallelized'
    )
    return t_first

def get_change_probability(df):
    pivot_probability = df.pivot_table(
        index=["source_label", "target_label"],
        columns="period",
        values="mean_prob_weighted",
        fill_value=0,
        ).reset_index()
    pivot_probability["diff"] = pivot_probability["2000-2100"] - pivot_probability["1850-1900"]
    
    total_future = pivot_probability["2000-2100"].sum()
    total_hist = pivot_probability["1850-1900"].sum()
    
    changed = pivot_probability[pivot_probability.source_label != pivot_probability.target_label].copy()
    past_prob = changed['1850-1900'].sum()/total_hist
    future_prob = changed['2000-2100'].sum()/total_future

    return past_prob, future_prob

def get_net_change_df(df):
    pivot_area = df.pivot_table(
        index=["source_label", "target_label"],
        columns="period",
        values="mean_area",
        fill_value=0,
        ).reset_index()
    
    area_change = pivot_area[pivot_area.source_label != pivot_area.target_label].copy()
    exits = area_change.groupby('source_label')['2000-2100'].sum().reset_index()
    exits.columns = ['label', 'exit']
    
    entrances = area_change.groupby('target_label')['2000-2100'].sum().reset_index()
    entrances.columns = ['label', 'entrances']
    
    net_change = pd.merge(exits, entrances)
    net_change['exit'] = -1*net_change.exit
    net_change['net'] = net_change.exit + net_change.entrances
    
    net_df = net_change.melt(id_vars='label').reset_index()
    net_df = net_df.sort_values(by='value')

    return net_df

def get_heatmap(df, holdridge_zones):
    heatmap_data = df.pivot(index="source_label", columns="target_label", values="mean_prob")
    heatmap_data = heatmap_data.reindex(
        index=holdridge_zones,
        columns=holdridge_zones
    )
    return heatmap_data

def get_change_prob(ds, tol=0.10):
    total_land_area = ds.land_area.sum().values
    sure_change = ((xr.where(ds >= (1 - tol), 1, 0))*(ds.land_area)).sum().values/total_land_area*100.0
    stable = ((xr.where(ds <= tol, 1, 0))*(ds.land_area)).sum().values/total_land_area*100.0

    return sure_change, stable, 100 - (sure_change + stable)


def sph2cart(lat, lon):
    """Convert lat/lon in degrees to 3D Cartesian coordinates on unit sphere."""
    lat_r = np.radians(lat)
    lon_r = np.radians(lon)
    x = np.cos(lat_r) * np.cos(lon_r)
    y = np.cos(lat_r) * np.sin(lon_r)
    z = np.sin(lat_r)
    return np.vstack((x, y, z)).T


def compute_displacement_one_zone(zone, hlz_ds, variable, year0=2000,
                                  year1=2095):
    
    z0 = hlz_ds[variable].sel(year=year0)
    z1 = hlz_ds[variable].sel(year=year1)

    # extract lat/lon arrays, adjusting lon to [-180, 180]
    mask = (hlz_ds.landmask == 1) & (hlz_ds.lat > -60)
    lats = z0.lat.values
    lons = np.where(z0.lon.values > 180, z0.lon.values - 360, z0.lon.values)

    displacement_km = np.full(z0.shape, 9999, dtype=float)
    
    # origin and destination masks for this zone
    origin_mask = (z0 == zone) & mask
    dest_mask = (z1 == zone) & mask

    if dest_mask.sum() == 0:
        return None

    # get coordinate pairs for origins and destinations
    origin_idx = np.argwhere(origin_mask.values)
    dest_idx = np.argwhere(dest_mask.values)
    
    if len(origin_idx) == 0:
        return None
    
    origin_pts = [(float(lats[i]), float(lons[j])) for i, j in origin_idx]
    dest_pts = [(float(lats[i]), float(lons[j])) for i, j in dest_idx]
    
    # convert to 3D Cartesian coords
    origin_cart = sph2cart(*zip(*origin_pts))
    dest_cart = sph2cart(*zip(*dest_pts))

    # build KDTree of destinations
    tree = cKDTree(dest_cart)

    # query nearest neighbor for each origin
    chord_dists, _ = tree.query(origin_cart, k=1)

    # convert chord length to great circle distance
    R = 6371.0  # Earth radius km
    gc_dists = 2 * R * np.arcsin(np.clip(chord_dists / 2, -1, 1))

    for (i, j), d in zip(origin_idx, gc_dists):
        displacement_km[i, j] = d
        
    valid_mask = (hlz_ds.landmask == 1) & (hlz_ds.lat > -60) & (hlz_ds.landfrac > 0.0)
    
    disp_da = xr.DataArray(displacement_km, coords=z0.coords,
                           dims=z0.dims, name="dist")
    
    disp_da = disp_da.where(disp_da != 9999)
    disp_da = disp_da.where(valid_mask)
    
    return disp_da
    
    
def compute_displacement(hlz_ds, variable, ensemble, zones, year0=2000,
                         year1=2095, max_distance_km=5000):
    
    z0 = hlz_ds[variable].sel(year=year0).sel(ensemble=ensemble)
    z1 = hlz_ds[variable].sel(year=year1).sel(ensemble=ensemble)

    # extract lat/lon arrays, adjusting lon to [-180, 180]
    mask = (hlz_ds.landmask == 1) & (hlz_ds.lat > -60)
    lats = z0.lat.values
    lons = np.where(z0.lon.values > 180, z0.lon.values - 360, z0.lon.values)

    displacement_km = np.full(z0.shape, 9999, dtype=float)
    

    for zone in zones:
        
        # origin and destination masks for this zone
        origin_mask = (z0 == zone) & mask
        dest_mask = (z1 == zone) & mask

        if dest_mask.sum() == 0:
            continue

        # get coordinate pairs for origins and destinations
        origin_idx = np.argwhere(origin_mask.values)
        dest_idx = np.argwhere(dest_mask.values)
        if len(origin_idx) == 0:
            continue

        origin_pts = [(float(lats[i]), float(lons[j])) for i, j in origin_idx]
        dest_pts = [(float(lats[i]), float(lons[j])) for i, j in dest_idx]

        # convert to 3D Cartesian coords
        origin_cart = sph2cart(*zip(*origin_pts))
        dest_cart = sph2cart(*zip(*dest_pts))

        # build KDTree of destinations
        tree = cKDTree(dest_cart)

        # query nearest neighbor for each origin
        chord_dists, _ = tree.query(origin_cart, k=1)

        # convert chord length to great circle distance
        R = 6371.0  # Earth radius km
        gc_dists = 2 * R * np.arcsin(np.clip(chord_dists / 2, -1, 1))
        gc_dists_capped = np.minimum(gc_dists, max_distance_km)

        for (i, j), d in zip(origin_idx, gc_dists_capped):
            displacement_km[i, j] = d
    
    valid_mask = (hlz_ds.landmask == 1) & (hlz_ds.lat > -60) & (hlz_ds.landfrac > 0.0)
    
    disp_da = xr.DataArray(displacement_km, coords=z0.coords,
                           dims=z0.dims, name="dist")
    
    disp_da = disp_da.where(disp_da != 9999)
    disp_da = disp_da.where(valid_mask) 
    
    return disp_da
    
def calc_migration_distance(hlz_ens, var, indices, max_distance_km=5000):
    ensembles = hlz_ens.ensemble.values
    change_dat = []
    for ens in ensembles:
        displacement_ds = compute_displacement(hlz_ens, var, ens, indices,
                                               max_distance_km=max_distance_km)
        change_dat.append(displacement_ds)
    disp_ens = xr.concat(change_dat, dim="ensemble")
    disp_ens = disp_ens.assign_coords(ensemble=hlz_ens.ensemble.values)
    
    return disp_ens


def get_prob_exceedance_area(lens_clim, exceed_dat):
    
    land_weight = lens_clim.land_area.where(lens_clim.landfrac > 0)
    land_weight = land_weight.where(land_weight.lat > -60.0)
    total_area = land_weight.sum()

    dat = exceed_dat*land_weight
    dat = dat.chunk({'lat': 48, 'lon': 48, 'year': 50})
    dsum = dat.sum(dim=['lat', 'lon'])/total_area

    return dsum


def get_unique_biome_counts(da, landfrac):
    """
    Calculates the number of unique biome IDs across the 'ensemble' dimension.
    Works for (year, ensemble, lat, lon).
    """
    def _n_unique(arr):
        return np.array([len(np.unique(arr[:, i])) for i in range(arr.shape[1])])

    stacked = da.stack(pixel=('year', 'lat', 'lon'))
    
    unique_counts = xr.apply_ufunc(
        _n_unique,
        stacked,
        input_core_dims=[['ensemble', 'pixel']],
        output_core_dims=[['pixel']],
        vectorize=False, 
        dask="parallelized",
        output_dtypes=[int]
    )
    da = unique_counts.unstack('pixel')
    return da.where(landfrac > 0).where(da.lat > -60)

def calculate_ensemble_entropy(da, landfrac):
    """
    Calculates Shannon Entropy across the 'ensemble' dimension.
    da: DataArray with dims (year, ensemble, lat, lon)
    """
    unique_biomes = np.unique(da.values)
    unique_biomes = unique_biomes[~np.isnan(unique_biomes)]

    entropy = xr.zeros_like(da.isel(ensemble=0), dtype=float).drop_vars('ensemble')
    total_members = float(da.sizes['ensemble'])

    for biome_id in unique_biomes:
        p = (da == biome_id).sum(dim='ensemble') / total_members
        term = -p * np.log(p.where(p > 0))
        entropy += term.fillna(0)
    entropy = entropy.where(landfrac > 0).where(entropy.lat > -60)
    return entropy

def get_regional_avg(da, land_area, regions, exclude_list=['WAN', 'EAN']):
    
    mask = regions.mask(da.lon, da.lat)
    
    regional_list = []
    for i in regions.numbers:
        abbrev = regions.abbrevs[i]
        if abbrev in exclude_list: 
            continue
        region_mask = (mask == i)
        
        # subset land_area and da
        reg_land = land_area.where(region_mask)
        reg_var = da.where(region_mask)
        
        if reg_land.sum() > 0.0:
            
            # weighted mean over
            avg = (reg_var * reg_land).sum(dim=['lat', 'lon']) / reg_land.sum()
            regional_list.append(avg.assign_coords(region=abbrev))
        
    return xr.concat(regional_list, dim='region')

def get_regional_stability(ds, land_area, regions):

    mask = regions.mask(ds.lon, ds.lat)
    is_stable = ds.num_changes == 0
    regional_data = []
    exclude_list = ['WAN', 'EAN', 'ANT']
    
    for i in regions.numbers:
        abbrev = regions.abbrevs[i]
        if abbrev in exclude_list:
            continue
        
        region_mask = (mask == i)
        reg_land = land_area.where(region_mask)
        reg_stable = is_stable.where(region_mask)
        
        if reg_land.sum() > 0:
            reg_percent = (reg_stable * reg_land).sum(dim=['lat', 'lon']) / reg_land.sum() * 100
            reg_percent = reg_percent.assign_coords(region=abbrev)
            regional_data.append(reg_percent)
    
    return xr.concat(regional_data, dim='region')
    

def get_prob_life_change(ds, regions, land_area, baseline):

    mask = regions.mask(ds.lon, ds.lat)
    greater_than_base = ds.num_changes > baseline.num_changes
    regional_data = []
    exclude_list = ['WAN', 'EAN', 'ANT']

    for i in regions.numbers:
        abbrev = regions.abbrevs[i]
        if abbrev in exclude_list:
            continue

        region_mask = (mask == i)
        reg_land = land_area.where(region_mask)
        reg_prob = greater_than_base.where(region_mask)

        if reg_land.sum() > 0:
            reg_percent = (reg_prob * reg_land).sum(dim=['lat', 'lon']) / reg_land.sum()
            reg_percent = reg_percent.assign_coords(region=abbrev)
            regional_data.append(reg_percent)

    return xr.concat(regional_data, dim='region')
    
def get_bootstrapped_prob_df(da):
    
    mask = (da > 0)
    mask_numeric = mask.astype(float) 
    n_members = len(mask_numeric.ensemble)
    
    iterations = 1000
    bootstrap_means = []
    for i in range(iterations):
        rand_idx = np.random.randint(0, n_members, size=n_members)
        resampled_mean = mask_numeric.isel(ensemble=rand_idx).mean('ensemble')
        bootstrap_means.append(resampled_mean)
    
    dist = xr.concat(bootstrap_means, dim='iteration')
    
    low_ci = dist.quantile(0.05, dim='iteration')
    high_ci = dist.quantile(0.95, dim='iteration')
    true_mean = mask_numeric.mean('ensemble')
    df = pd.DataFrame({
        'year': low_ci.year,
        'low_ci': low_ci,
        'high_ci': high_ci,
        'mean_prob': true_mean
    })

    return df

def get_prob_changes(da_point):
    start_year = 1950
    years = np.linspace(1980, 2094, 115)
    n_changes_list = []
    for year in years:
        transient_da = da_point.sel(year=slice(start_year, year))
        _, _, n_changes = last_persistent_point_ens(transient_da)
        n_changes['year'] = year
        n_changes_list.append(n_changes)
    return xr.concat(n_changes_list, dim='year')

def calculate_entropy(pixel_clusters):

    valid_clusters = pixel_clusters[~np.isnan(pixel_clusters)]

    if len(valid_clusters) == 0:
        return np.nan
    
    counts = np.bincount(valid_clusters.astype(int), minlength=3)
    
    probs = counts / counts.sum()
    
    return entropy(probs)
    
def classify_climate_dirs(P_dir, A_dir, landfrac):
    
    less_precip_more_arid = (P_dir < 0.0) & (A_dir > 0.0)
    more_precip_less_arid = (P_dir > 0.0) & (A_dir < 0.0)
    more_precip_more_arid = (P_dir > 0.0) & (A_dir > 0.0)

    classification = xr.where(less_precip_more_arid, 0, -1)
    classification = xr.where(more_precip_less_arid, 1, classification)
    classification = xr.where(more_precip_more_arid, 2, classification)
    return classification.where(landfrac > 0).where(classification.lat > -60)
    
def classify_climate_dir_2(P_dir, A_dir, landfrac):
    
    less_precip_more_arid = (P_dir < -0.3) & (A_dir > 0.3)
    more_precip_less_arid = (P_dir > 0.3) & (A_dir < -0.3)
    
    more_precip_more_arid_wet = (P_dir > 0.3) & (A_dir < 0.3)
    more_precip_more_arid_dry = (P_dir < 0.3) & (A_dir > 0.3)

    classification = xr.where(less_precip_more_arid, 0, -1) # drier definitely
    classification = xr.where(more_precip_less_arid, 1, classification) # wetter definitely
    classification = xr.where(more_precip_more_arid_wet, 1, classification)
    classification = xr.where(more_precip_more_arid_dry, 0, classification)

    return classification.where(landfrac > 0).where(classification.lat > -60)


def bundle_climate_space(clim_space, nyrs_data):
    
    clim_trend_mn = clim_space.climate_trend.mean(dim='ensemble')
    clim_trend_sd = clim_space.climate_trend.std(dim='ensemble')
    clim_trend_s2n = np.abs(clim_trend_mn)/clim_trend_sd
    
    biotemp_trend_mn = (clim_space.slope_temperature_T*nyrs_data).mean(dim='ensemble')
    biotemp_trend_sd = (clim_space.slope_temperature_T*nyrs_data).std(dim='ensemble')
    biotemp_trend_s2n = np.abs(biotemp_trend_mn)/biotemp_trend_sd
    
    precip_trend_mn = (clim_space.slope_precipitation_T*nyrs_data).mean(dim='ensemble')
    precip_trend_sd = (clim_space.slope_precipitation_T*nyrs_data).std(dim='ensemble')
    precip_trend_s2n = np.abs(precip_trend_mn)/precip_trend_sd
    
    aridity_trend_mn = (clim_space.slope_aridity_T*nyrs_data).mean(dim='ensemble')
    aridity_trend_sd = (clim_space.slope_aridity_T*nyrs_data).std(dim='ensemble')
    aridity_trend_s2n = np.abs(aridity_trend_mn)/aridity_trend_sd

    out_ds = xr.Dataset({
        'climate_trend_mn': clim_trend_mn,
        'climate_trend_sd': clim_trend_sd,
        'climate_trend_s2n': clim_trend_s2n,
        'biotemp_trend_mn': biotemp_trend_mn,
        'biotemp_trend_sd': biotemp_trend_sd,
        'biotemp_trend_s2n': biotemp_trend_s2n,
        'precip_trend_mn': precip_trend_mn,
        'precip_trend_sd': precip_trend_sd,
        'precip_trend_s2n': precip_trend_s2n,
        'aridity_trend_mn': aridity_trend_mn,
        'aridity_trend_sd': aridity_trend_sd,
        'aridity_trend_s2n': aridity_trend_s2n
    })
    
    return out_ds

def modal_agreement(ds, var, index):
    """
    For a DataArray with an 'ensemble' dimension,
    returns (modal_zone, agreement_fraction).
    """
    
    vals = ds[var].values  
    
    mode_result = mode(vals, axis=index, keepdims=True)
    modal_zone = mode_result.mode.squeeze(axis=index)      
    modal_count = mode_result.count.squeeze(axis=index)    
    
    n_ensemble = ds[var].sizes['ensemble']
    agreement_frac = modal_count / n_ensemble
    coords = {
    'year': ds.year,
    'lat':  ds.lat,
    'lon':  ds.lon,
    }
    modal_zone_da = xr.DataArray(
        modal_zone,
        coords=coords,
        dims=['year', 'lat', 'lon'],
        name='modal_zone'
    )
    agree_frac_da = xr.DataArray(
        agreement_frac,
        coords=coords,
        dims=['year', 'lat', 'lon'],
        name='modal_zone'
    )
    return modal_zone_da, agree_frac_da

def build_scenario_df(df_126, df_245, df_370):

    contemp = df_370[df_370.period == 'contemporary']
    contemp['SSP'] = 'contemporary'
    
    ssp245_2050 = df_245[df_245.period == 'mid-century']
    ssp245_2100 = df_245[df_245.period == 'future']
    ssp245_df = pd.concat([ssp245_2050, ssp245_2100])
    ssp245_df['SSP'] = 'SSP2-4.5'
    
    ssp370_2050 = df_370[df_370.period == 'mid-century']
    ssp370_2100 = df_370[df_370.period == 'future']
    ssp370_df = pd.concat([ssp370_2050, ssp370_2100])
    ssp370_df['SSP'] = 'SSP3-7.0'
    
    ssp126_2050 = df_126[df_126.period == 'mid-century']
    ssp126_2100 = df_126[df_126.period == 'future']
    ssp126_df = pd.concat([ssp126_2050, ssp126_2100])
    ssp126_df['SSP'] = 'SSP1-2.6'


    return pd.concat([contemp, ssp126_df, ssp245_df, ssp370_df])

def get_prop_diff(df_diff):
    
    df_diff = df_diff[df_diff.zone_name != 'boreal desert'].copy()
    df_prop = df_diff.melt(id_vars=['zone_name'],
                           value_vars=['prop_midcentury', 'prop_future'],
                           var_name='period', value_name='prop_change')
    df_prop['period'] = df_prop['period'].map({'prop_midcentury': 'mid-century', 'prop_future': 'future'})

    return df_prop
    
def print_prop_land_area_diff(ds, variable, y0=2000, y1=2050, y2=2095):
    
    # total percent of land change
    prop_2000_2050 = get_perc_land_change(ds[variable],
                                     ds.land_area,
                                     ds.landfrac,
                                     y0, y1)
    
    prop_2000_2100 = get_perc_land_change(ds[variable],
                                     ds.land_area,
                                     ds.landfrac,
                                     y0, y2)
        
    print(f"Proportion changed from {y0} - {y1}:")
    print(f"5th: {(prop_2000_2050.quantile(0.05, dim='ensemble').values)*100.0:.0f}%")
    print(f"25th: {(prop_2000_2050.quantile(0.25, dim='ensemble').values)*100.0:.0f}%")
    print(f"Mean: {(prop_2000_2050.mean(dim='ensemble').values)*100.0:.0f}%")
    print(f"SD: {(prop_2000_2050.std(dim='ensemble').values)*100.0:.0f}%")
    print(f"75th: {(prop_2000_2050.quantile(0.75, dim='ensemble').values)*100.0:.0f}%")
    print(f"95th: {(prop_2000_2050.quantile(0.95, dim='ensemble').values)*100.0:.0f}%")
    
    print(" ")
    print(f"Proportion changed from {y0} - {y2}:")
    print(f"5th: {(prop_2000_2100.quantile(0.05, dim='ensemble').values)*100.0:.0f}%")
    print(f"25th: {(prop_2000_2100.quantile(0.25, dim='ensemble').values)*100.0:.0f}%")
    print(f"Mean: {(prop_2000_2100.mean(dim='ensemble').values)*100.0:.0f}%")
    print(f"SD: {(prop_2000_2100.std(dim='ensemble').values)*100.0:.0f}%")
    print(f"75th: {(prop_2000_2100.quantile(0.75, dim='ensemble').values)*100.0:.0f}%")
    print(f"95th: {(prop_2000_2100.quantile(0.95, dim='ensemble').values)*100.0:.0f}%")
    
    
def print_prop_land_area(ds, variable, zone, y1=2050, y2=2095, type='equals'):
    
    # total percent of land change
    prop_2050 = get_perc_land_area(ds[variable], zone,
                                     ds.land_area,
                                     ds.landfrac,
                                     y1, type=type)
    
    prop_2100 = get_perc_land_area(ds[variable], zone,
                                     ds.land_area,
                                     ds.landfrac,
                                     y2, type=type)
    
    iqr_2050 = (prop_2050.quantile(0.75, dim='ensemble').values)*100.0 - (prop_2050.quantile(0.25, dim='ensemble').values)*100.0 
    iqr_2100 = (prop_2100.quantile(0.75, dim='ensemble').values)*100.0 - (prop_2100.quantile(0.25, dim='ensemble').values)*100.0 

    print(f"Proportion by {y1}:")
    print(f"5th: {(prop_2050.quantile(0.5, dim='ensemble').values)*100.0:.0f}%")
    print(f"Mean: {(prop_2050.mean(dim='ensemble').values)*100.0:.0f}%")
    print(f"95th: {(prop_2050.quantile(0.95, dim='ensemble').values)*100.0:.0f}%")
    print(f"SD: {(prop_2050.std(dim='ensemble').values)*100.0:.0f}%")
    
    print(" ")
    print(f"Proportion by {y2}:")
    print(f"5th: {(prop_2100.quantile(0.5, dim='ensemble').values)*100.0:.0f}%")
    print(f"Mean: {(prop_2100.mean(dim='ensemble').values)*100.0:.0f}%")
    print(f"95th: {(prop_2100.quantile(0.95, dim='ensemble').values)*100.0:.0f}%")
    print(f"SD: {(prop_2100.std(dim='ensemble').values)*100.0:.0f}%")


def print_change_props(df, zone_name):
    df_sub = df[df.zone_name == zone_name].copy()
    
    iqr_2050 = df_sub.prop_midcentury.quantile(0.75) - df_sub.prop_midcentury.quantile(0.25)
    iqr_2100 = df_sub.prop_future.quantile(0.75) - df_sub.prop_future.quantile(0.25)
    sd2_2050 = df_sub.prop_midcentury.quantile(0.975) - df_sub.prop_midcentury.quantile(0.025)
    sd2_2100 = df_sub.prop_future.quantile(0.975) - df_sub.prop_future.quantile(0.025)
    sd_2050 = df_sub.prop_midcentury.std()
    sd_2100 = df_sub.prop_future.std()
    
    print(f"Proportion changed from 2000 - 2050:")
    print(f"5th: {(df_sub.prop_midcentury.quantile(0.05)):.0f}%")
    print(f"Mean: {(df_sub.prop_midcentury.mean()):.0f}%")
    print(f"95th: {(df_sub.prop_midcentury.quantile(0.95)):.0f}%")
    print(f"SD: {(sd_2050):.0f}%")
    
    print(" ")
    print(f"Proportion changed from 2050 - 2100:")
    print(f"5th: {(df_sub.prop_future.quantile(0.05)):.0f}%")
    print(f"Mean: {(df_sub.prop_future.mean()):.0f}%")
    print(f"95th: {(df_sub.prop_future.quantile(0.95)):.0f}%")
    print(f"SD: {(sd_2100):.0f}%")
    
def print_gross_change_props(df, zone_name, y1=2050, y2=2095):
    df_sub = df[df.zone_name == zone_name].copy()
    df_y1 = df_sub[df_sub.year == y1].copy()
    df_y2 = df_sub[df_sub.year == y2].copy()
        
    print(f"Proportion gained from 2000 - 2050:")
    print(f"5th: {(df_y1.prop_gain_p05.values[0]):.0f}%")
    print(f"Mean: {(df_y1.prop_gain_mean.values[0]):.0f}%")
    print(f"95th: {(df_y1.prop_gain_p95.values[0]):.0f}%")
    
    print(" ")
    print(f"Proportion lost from 2000 - 2050:")
    print(f"5th: {(df_y1.prop_loss_p05.values[0]):.0f}%")
    print(f"Mean: {(df_y1.prop_loss_mean.values[0]):.0f}%")
    print(f"95th: {(df_y1.prop_loss_p95.values[0]):.0f}%")
    
    print("------------------------------------------------")
    
    print(f"Proportion gained from 2000 - 2095:")
    print(f"5th: {(df_y2.prop_gain_p05.values[0]):.0f}%")
    print(f"Mean: {(df_y2.prop_gain_mean.values[0]):.0f}%")
    print(f"95th: {(df_y2.prop_gain_p95.values[0]):.0f}%")
    
    print(" ")
    print(f"Proportion lost from 2000 - 2095:")
    print(f"5th: {(df_y2.prop_loss_p05.values[0]):.0f}%")
    print(f"Mean: {(df_y2.prop_loss_mean.values[0]):.0f}%")
    print(f"95th: {(df_y2.prop_loss_p95.values[0]):.0f}%")
    

def get_boundary_cells(zone_map, zone_id, landmask):
    """
    Find cells that are ON THE EDGE of zone_id —
    i.e. they are zone_id but have at least one neighbor that is a 
    DIFFERENT LAND ZONE (not ocean).
    """
    landmask_vals = landmask.values.astype(bool)
    is_zone = (zone_map.values == zone_id) & landmask_vals
    #is_zone = (np.isin(zone_map.values, zone_id)) & landmask_vals
    
    has_different_land_neighbor = np.zeros_like(is_zone, dtype=bool)
    
    for shift, axis in [(1,0),(-1,0),(1,1),(-1,1)]:
        # shift the zone mask
        shifted_zone = np.roll(is_zone,        shift, axis=axis)
        # shift the landmask
        shifted_land = np.roll(landmask_vals,  shift, axis=axis)
        
        # neighbor is a different land zone if:
        # - current cell is zone_id
        # - neighbor is land
        # - neighbor is NOT zone_id
        different_land_neighbor = is_zone & shifted_land & ~shifted_zone
        has_different_land_neighbor |= different_land_neighbor
    
    return has_different_land_neighbor  # (lat, lon) boolean

def get_zonal_migration(ds, zone, variable, years, landmask):

    all_speed_das = []
    all_dist_das = []
    all_dist_orig_das = []
    all_boundary_das = []
    ensembles = ds.ensemble.values
    for ensemble in ensembles:
        
        da_ens = ds.sel(ensemble=ensemble)
        
        ensemble_speed = []
        ensemble_dist = []
        ensemble_boundary = []
        ensemble_dist_orig = []
        
        for y0, y1 in zip(years, years[1:]):
            
            z0 = da_ens[variable].sel(year=y0)

            boundary_mask = get_boundary_cells(z0, zone, landmask)
            boundary_da = xr.DataArray(boundary_mask, dims=['lat','lon'],
                                        coords={'lat': da_ens.lat, 
                                       'lon': da_ens.lon})
    
            disp_orig = compute_displacement_one_zone(
                zone, da_ens, variable, year0=years[0], year1=y1
            )

            if disp_orig is not None:
                disp_orig['year'] = y1
                ensemble_dist_orig.append(disp_orig)

            disp = compute_displacement_one_zone(
                zone, da_ens, variable, year0=y0, year1=y1
                )
            if disp is None:
                continue

            speed = disp / (y1 - y0) * 10  # km/decade
            disp['year'] = y1
            speed['year'] = y1
            boundary_da['year'] = y1
            
            ensemble_boundary.append(boundary_da)
            ensemble_speed.append(speed)
            ensemble_dist.append(disp)

        ensemble_boundary_da = xr.concat(ensemble_boundary, dim='year')
        ensemble_boundary_da['ensemble'] = ensemble

        ensemble_speed_da = xr.concat(ensemble_speed, dim='year')
        ensemble_speed_da['ensemble'] = ensemble

        ensemble_dist_da = xr.concat(ensemble_dist, dim='year')
        ensemble_dist_da['ensemble'] = ensemble

        ensemble_dist_orig_da = xr.concat(ensemble_dist_orig, dim='year')
        ensemble_dist_orig_da['ensemble'] = ensemble
        
        all_speed_das.append(ensemble_speed_da)
        all_dist_das.append(ensemble_dist_da)
        all_boundary_das.append(ensemble_boundary_da)
        all_dist_orig_das.append(ensemble_dist_orig_da)
    
    bound_da = xr.concat(all_boundary_das, dim='ensemble')
    speed_da = xr.concat(all_speed_das, dim='ensemble')
    dist_da = xr.concat(all_dist_das, dim='ensemble')
    dist_orig_da = xr.concat(all_dist_orig_das, dim='ensemble')

    out_ds = xr.Dataset({'boundaries': bound_da,
                    'distance': dist_da,
                    'distance_orig': dist_orig_da,
                    'speed': speed_da})

    return out_ds
    
def get_northern_boundary_by_lon(zone_da, zone_id, landmask, lon_slice=slice(190, 310)):
    """
    For each longitude, year, and ensemble member, find the northernmost 
    latitude where zone_id exists.
    
    Returns: DataArray (year, ensemble, lon) of northern boundary latitude
    """
    da = zone_da.sel(lon=lon_slice)
    lm = landmask.sel(lon=lon_slice)
    
    is_zone = (da == zone_id) & lm.astype(bool)  # (year, ensemble, lat, lon)
    
    lat_broadcast = da.lat * xr.ones_like(is_zone)
    
    # northernmost lat at each longitude
    northern_lat = lat_broadcast.where(is_zone).max(dim='lat') 
    
    return northern_lat  # degrees latitude

def format_coordinates(lat, lon):

    if lon > 180:
        lon -= 360
    
    lat_dir = 'N' if lat >= 0 else 'S'
    lat_val = abs(round(lat, 2))

    lon_dir = 'E' if lon >= 0 else 'W'
    lon_val = abs(round(lon, 2))

    return f"{lat_val:.2f}°{lat_dir}, {lon_val:.2f}°{lon_dir}"

def get_site_das(sites, names, plumber_sites, da):
    da_list = []
    name_list = []
    for i, site in enumerate(sites):
        sub_df = plumber_sites[plumber_sites.Site == site]
        site_lat = sub_df.Lat.values[0]
        site_lon = sub_df.Lon.values[0] % 360
        da_list.append(da.sel(lat=site_lat, method='nearest').sel(lon=site_lon, method='nearest'))
        name_list.append(f"{names[i]} ({format_coordinates(site_lat, site_lon)})")

    return da_list, name_list

def keep_north_or_south_border(border_da, type):
    """
    For each longitude, keep only the northernmost or southernmost True cell.
    Returns boolean DataArray of same shape.
    """
    # get lat values as array
    lats = border_da.lat.values
    result = xr.zeros_like(border_da, dtype=bool)
    
    for j, lon in enumerate(border_da.lon.values):
        col = border_da.sel(lon=lon).values  # (lat,) boolean
        # find northernmost True — lats are ordered S to N so take last True
        true_indices = np.where(col)[0]
        if len(true_indices) == 0:
            continue

        if type == 'north':
            northernmost_idx = true_indices[-1]  # last = northernmost
            result.values[northernmost_idx, j] = True
        elif type == 'south':
            southernmost = true_indices[0]  # first = southernmost
            result.values[southernmost, j] = True
        else:
            print('unknown border type')
            return None
    return result


def get_north_or_south_border(da, zone, landmask, type):
    
    boundary = get_boundary_cells(da, zone, landmask)
    boundary_da = xr.DataArray(boundary, dims=['lat','lon'],
                                        coords={'lat': da.lat, 
                                       'lon': da.lon})
    return keep_north_or_south_border(boundary_da, type)


def compute_boundary_displacement(hlz_da, zone, y0, y1, landmask, landarea, type):
    
    boundary_y0 = get_north_or_south_border(hlz_da.sel(year=y0), zone, landmask, type)
    boundary_y1 = get_north_or_south_border(hlz_da.sel(year=y1), zone, landmask, type)

    lats = boundary_y0.lat.values
    lons = np.where(boundary_y0.lon.values > 180, boundary_y0.lon.values - 360,
                    boundary_y0.lon.values)
    displacement_km = np.full(boundary_y0.shape, 9999, dtype=float)

    origin_idx = np.argwhere(boundary_y0.values)
    dest_idx = np.argwhere(boundary_y1.values)
    
    origin_pts = [(float(lats[i]), float(lons[j])) for i, j in origin_idx]
    dest_pts = [(float(lats[i]), float(lons[j])) for i, j in dest_idx]

    # 3D cartesian coordinates
    origin_cart = sph2cart(*zip(*origin_pts))
    dest_cart = sph2cart(*zip(*dest_pts))

    tree = cKDTree(dest_cart)
    chord_dists, _ = tree.query(origin_cart, k=1)

    R = 6371.0  # Earth radius km
    gc_dists = 2 * R * np.arcsin(np.clip(chord_dists / 2, -1, 1))

    for (i, j), d in zip(origin_idx, gc_dists):
        displacement_km[i, j] = d

    disp_da = xr.DataArray(displacement_km, coords=boundary_y0.coords,
                           dims=boundary_y0.dims, name="dist")
    disp_da = disp_da.where(disp_da != 9999)
    
    land_weight = landarea.where(~np.isnan(disp_da))
    cf = 1 / land_weight.sum(dim=['lat', 'lon']).values
    area_weighted = land_weight * disp_da
    weighted_mean = cf * area_weighted.sum(dim=["lat", "lon"])

    return weighted_mean

def get_zonal_area(hlz_da, year, zone_id, landmask, landarea):
    da = hlz_da.sel(year=year)
    is_zone = (da == zone_id) & landmask.astype(bool)
    zonal_area = is_zone*landarea.where(is_zone == 1)
    return zonal_area.sum(dim=['lat', 'lon']).values

def get_boundary_migration(hlz_ds, var, zone, years, lon_slice, lat_slice, landmask, landarea, type):
    
    landmask_slice = landmask.sel(lon=lon_slice).sel(lat=lat_slice)
    landarea_slice = landarea.sel(lon=lon_slice).sel(lat=lat_slice)
    
    df_list = []
    ensembles = hlz_ds.ensemble.values
    for ensemble in ensembles:
        
        hlz_da = hlz_ds[var].sel(ensemble=ensemble)
        hlz_da = hlz_da.sel(lon=lon_slice).sel(lat=lat_slice)
        
        displacement = []
        for year in years[1:]:
            displacement.append(compute_boundary_displacement(hlz_da, zone, years[0], year,
                                                              landmask_slice, landarea_slice, type).values)
        ens_df = pd.DataFrame({'year': years[1:], 'distance': displacement})
        ens_df['ensemble'] = ensemble
        df_list.append(ens_df)
    displacement_df = pd.concat(df_list)
    
    baseline_df = displacement_df[displacement_df.year < 1900].copy()
    baseline_means = baseline_df.groupby(['ensemble']).distance.mean().reset_index()
    
    merged_df = displacement_df.merge(baseline_means, on='ensemble', suffixes=('_future', '_baseline'))
    merged_df['distance'] = merged_df.distance_future - merged_df.distance_baseline
    
    merged_df['year_diff'] = merged_df['year'] - 1855
    merged_df['speed'] = merged_df.distance / merged_df.year_diff * 10

    return merged_df

def get_proportion_lost(hlz_ds, var, years, zone, lon_slice, lat_slice, landmask, landarea):

    landmask_slice = landmask.sel(lon=lon_slice).sel(lat=lat_slice)
    landarea_slice = landarea.sel(lon=lon_slice).sel(lat=lat_slice)
    
    ensembles = hlz_ds.ensemble.values
    ensemble_list = []
    for ensemble in ensembles:
        hlz_da = hlz_ds[var].sel(ensemble=ensemble)
        hlz_da = hlz_da.sel(lon=lon_slice).sel(lat=lat_slice)
        
        area_list = []
        for year in years:
            zonal_area = get_zonal_area(hlz_da, year, zone, landmask_slice, landarea_slice)
            area_list.append(zonal_area)

        ensemble_df = pd.DataFrame({'year': years,
                                   'zonal_area': area_list})
        ensemble_df['ensemble'] = ensemble
        ensemble_list.append(ensemble_df)
    
    prop_df = pd.concat(ensemble_list)
    baseline = prop_df[prop_df.year <= 1900].copy()
    baseline_df = baseline.groupby(['ensemble']).zonal_area.mean().reset_index()
    merged_df = prop_df.merge(baseline_df, on='ensemble', suffixes=('_future', '_baseline'))
    merged_df['prop_left'] = (merged_df.zonal_area_future/merged_df.zonal_area_baseline) * 100
    merged_df['prop_left'] = np.clip(merged_df['prop_left'], 0, 100) 
    merged_df['prop_lost'] = 100.0 - merged_df.prop_left

    return merged_df

def get_mask(da, zone1, y1=2000, y2=2095):
    da_y1 = da.sel(year=y1)
    da_y2 = da.sel(year=y2)
    mask_y1 = (da_y1 == zone1)
    return (da_y2 != zone1) & mask_y1
        
def get_total_avoiable(da_high, da_low, y1, y2, area, landfrac):
    da_high_y1 = da_high.sel(year=y1)
    da_high_y2 = da_high.sel(year=y2)
    shifted_high = (da_high_y1 != da_high_y2)

    da_low_y1 = da_low.sel(year=y1)
    da_low_y2 = da_low.sel(year=y2)
    shifted_low = (da_low_y1 != da_low_y2)

    avoidable = shifted_high & ~shifted_low & (landfrac > 0.0) & (landfrac.lat > -60)
    
    area_high = (shifted_high * area).sum(dim=['lat', 'lon']).values
    area_avoided = (avoidable * area).sum(dim=['lat', 'lon']).values
    return area_avoided/area_high*100
    
def get_mapped_avoidance(da_high, da_low, y1, y2, landfrac):
    da_high_y1 = da_high.sel(year=y1)
    da_high_y2 = da_high.sel(year=y2)
    shifted_high = (da_high_y1 != da_high_y2)

    da_low_y1 = da_low.sel(year=y1)
    da_low_y2 = da_low.sel(year=y2)
    shifted_low = (da_low_y1 != da_low_y2)

    stable    = ~shifted_high & ~shifted_low & (landfrac > 0.0)
    avoidable = shifted_high & ~shifted_low & (landfrac > 0.0)
    committed = shifted_high & shifted_low & (landfrac > 0.0)
    unexpected = ~shifted_high & shifted_low & (landfrac > 0.0)
    classification = xr.where(stable, 0, -1)
    classification = xr.where(committed, 1, classification)
    classification = xr.where(avoidable, 2, classification)
    classification = xr.where(unexpected, 3, classification)
    
    return classification.where(landfrac > 0.0).where(classification.lat > -60)


def get_percent_avoided_3way(da_ssp1, da_ssp2, da_ssp3, zone, y1, y2, area):
    
    s1 = get_mask(da_ssp1, zone, y1, y2)
    s2 = get_mask(da_ssp2, zone, y1, y2)
    s3 = get_mask(da_ssp3, zone, y1, y2)
    
    was_zone = (da_ssp3.sel(year=y1) == zone)
    
    stable = ~s1 & ~s2 & ~s3 & was_zone # nobody shifts
    ssp3_only = ~s1 & ~s2 & s3 & was_zone # fully avoidable: only worst case shifts
    ssp23_only = ~s1 & s2 & s3 & was_zone # partially avoidable: avoided under SSP1
    committed = s1 & s2 & s3 & was_zone # all scenarios shift — unavoidable

    area_zone_2000 = (was_zone * area).sum(dim=['lat', 'lon']).values
    area_ssp3_only = (ssp3_only * area).sum(dim=['lat', 'lon']).values
    area_ssp23_only = (ssp23_only * area).sum(dim=['lat', 'lon']).values
    area_committed = (committed * area).sum(dim=['lat', 'lon']).values
    area_stable = (stable * area).sum(dim=['lat', 'lon']).values

    data = {
        'area_zone_2000': area_zone_2000,
        'area_ssp3': area_ssp3_only,
        'area_ssp23': area_ssp23_only,
        'area_committed': area_committed,
        'area_stable': area_stable
    }
    df = pd.DataFrame({k: np.atleast_1d(v) for k, v in data.items()})
    df['perc_ssp3'] = df.area_ssp3/df.area_zone_2000*100
    df['perc_ssp23'] = df.area_ssp23/df.area_zone_2000*100
    df['perc_comitted'] = df.area_committed/df.area_zone_2000*100
    df['perc_stable'] = df.area_stable/df.area_zone_2000*100

    return df


def get_percent_avoided(da_high, da_low, zone1, area):
    shifted_high = get_mask(da_high, zone1, 2000, 2095)
    shifted_low = get_mask(da_low, zone1, 2000, 2095)
    was_zone = (da_high.sel(year=2000) == zone1)
    
    avoidable = shifted_high & ~shifted_low & was_zone
    committed = shifted_high & shifted_low & was_zone
    unexpected = ~shifted_high & shifted_low & was_zone
    stable    = ~shifted_high & ~shifted_low & was_zone

    area_zone_2000 = (was_zone * area).sum(dim=['lat', 'lon']).values
    area_high = (shifted_high * area).sum(dim=['lat', 'lon']).values
    area_avoided = (avoidable * area).sum(dim=['lat', 'lon']).values
    area_committed = (committed * area).sum(dim=['lat', 'lon']).values
    area_unexpected = (unexpected * area).sum(dim=['lat', 'lon']).values
    area_stable = (stable * area).sum(dim=['lat', 'lon']).values

    data = {
        'area_zone_2000': area_zone_2000,
        'area_high': area_high,
        'area_avoided': area_avoided,
        'area_committed': area_committed,
        'area_unexpected': area_unexpected,
        'area_stable': area_stable,
    }
    df = pd.DataFrame({k: np.atleast_1d(v) for k, v in data.items()})
    df['perc_avoidable'] = df.area_avoided/df.area_zone_2000*100
    df['perc_committed'] = df.area_committed/df.area_zone_2000*100
    df['perc_unexpected'] = df.area_unexpected/df.area_zone_2000*100
    df['perc_stable'] = df.area_stable/df.area_zone_2000*100

    return df

def get_prob_areas(prob_da, land_weight, total_land_area):
    
    mask_mod = xr.where((prob_da >= 0.2) & (prob_da <= 0.6), 1, 0)
    land_weighted_mod = mask_mod*land_weight
    prop_mod = (land_weighted_mod.sum(dim=['lat', 'lon'])/total_land_area)*100.0

    mask_high = xr.where(prob_da > 0.8, 1, 0)
    land_weighted_high = mask_high*land_weight
    prop_high = (land_weighted_high.sum(dim=['lat', 'lon'])/total_land_area)*100.0

    return prop_mod.values, prop_high.values

def get_avoidable_df(da_high, da_low, collapsed_zones, land_weight):
    dats = []
    for i, zone in enumerate(collapsed_zones):
        df = get_percent_avoided(da_high, da_low, i, land_weight)
        df['zone'] = zone
        dats.append(df)
    return pd.concat(dats)
    
def average_avoidable_df(avoidable_df, collapsed_zones):
    avoidable_df = avoidable_df.groupby(['zone']).agg(
        avoid_mean=('perc_avoidable', 'mean'),
        avoid_p05=('perc_avoidable', lambda x: x.quantile(0.05)),
        avoid_p95=('perc_avoidable', lambda x: x.quantile(0.95)),
        committed_mean=('perc_committed', 'mean'),
        committed_std=('perc_committed', 'std'),
        committed_p05=('perc_committed', lambda x: x.quantile(0.05)),
        committed_p95=('perc_committed', lambda x: x.quantile(0.95)),
        stable_mean=('perc_stable', 'mean'),
        stable_std=('perc_stable', 'std'),
        stable_p05=('perc_stable', lambda x: x.quantile(0.05)),
        stable_p95=('perc_stable', lambda x: x.quantile(0.95)),
        unexpected_mean=('perc_unexpected', 'mean'),
        unexpected_std=('perc_unexpected', 'std'),
        unexpected_p05=('perc_unexpected', lambda x: x.quantile(0.05)),
        unexpected_p95=('perc_unexpected', lambda x: x.quantile(0.95))
    ).reset_index()
    zone_order = [z for z in list(collapsed_zones) if z in avoidable_df['zone'].tolist()]
    avoidable_df = avoidable_df.set_index('zone').loc[zone_order].reset_index()

    return avoidable_df

def get_year_of_first_shift(nchanges, baseline):

    forced_changes = (nchanges.num_changes > baseline.num_changes)
    first_year = forced_changes.idxmax(dim='year')
    never_shifted = ~forced_changes.any(dim='year')
    first_year = first_year.where(~never_shifted)
    return first_year
    
def get_mapped_avoidance_3way(da_ssp1, da_ssp2, da_ssp3, y1, y2, landfrac):
    """
    Classifies each grid cell based on which SSPs shift between y1 and y2.
    
    SSP1 = lowest emissions (most optimistic)
    SSP2 = middle
    SSP3 = highest emissions (worst case)
    """
    land = landfrac > 0.0

    def shifted(da):
        return (da.sel(year=y1) != da.sel(year=y2)) & land

    s1 = shifted(da_ssp1)
    s2 = shifted(da_ssp2)
    s3 = shifted(da_ssp3)

    stable = ~s1 & ~s2 & ~s3 # nobody shifts
    ssp3_only = ~s1 & ~s2 & s3 # fully avoidable: only worst case shifts
    ssp23_only = ~s1 & s2 & s3 # partially avoidable: avoided under SSP1
    committed = s1 & s2 & s3 # all scenarios shift — unavoidable

    classification = xr.where(stable,     0, 4)
    classification = xr.where(ssp3_only,  1, classification)  # fully avoidable
    classification = xr.where(ssp23_only, 2, classification)  # partially avoidable
    classification = xr.where(committed,  3, classification)  # committed

    return classification
    
    
def get_matched_ds(hlz_ds_370):
    ssp245_members = list(config.SSP_MEMBERS['BSSP245'].values())
    
    hlz_370_matched_245 = hlz_ds_370.sel(ensemble=ssp245_members)
    hlz_245_matched = hlz_ds_370.assign_coords(ensemble=ssp245_members)
    
    return hlz_245_matched, hlz_370_matched_245
    
def get_avoidable_df_3way(da_ssp1, da_ssp2, da_ssp3, collapsed_zones, y1, y2, area):
    dats = []
    for i, zone in enumerate(collapsed_zones):
        df = get_percent_avoided_3way(da_ssp1, da_ssp2, da_ssp3, i, y1, y2, area)
        df['zone'] = zone
        dats.append(df)
    return pd.concat(dats)

def first_run_of_n(mask, n):
    """Find the first year each ensemble member has N consecutive years with mask = True."""    
    
    # AND together N shifted arrays
    run = mask.copy()
    for i in range(1, n):
        run = run & mask.shift(year=i).fillna(False).astype(bool)
    
    # run is True at year Y if years Y, Y-1, ..., Y-(n-1) are all 3
    # so the run started n-1 years before Y
    first_year = run.idxmax(dim='year') - (n-1)
    # first_year = da.year.isel(year=first_idx) - (n - 1)
    
    # Mask members that never have a run of n consecutive 3s
    never = ~run.any(dim='year')
    first_year = first_year.where(~never)
    
    return first_year

def calculate_gross_losses(da, y1, y2, land_weight, land_frac, zone):
    da_y1 = da.sel(year=y1)
    da_y2 = da.sel(year=y2)
    
    was_zone = da_y1 == zone
    zone_loss = (da_y1 != da_y2) & (da_y1 == zone) & (land_frac > 0.0) & (land_frac.lat > -60)
    area_zone_y1 = (was_zone * land_weight).sum(dim=['lat', 'lon'])
    
    area_loss = (zone_loss * land_weight).sum(dim=['lat', 'lon'])
    
    return (area_loss/area_zone_y1)*100.0

def calculate_gross_gains(da, y1, y2, land_weight, land_frac, zone):
    da_y1 = da.sel(year=y1)
    da_y2 = da.sel(year=y2)
    
    was_zone = da_y1 == zone    
    zone_gain = (da_y1 != da_y2) & (da_y2 == zone) & (land_frac > 0.0) & (land_frac.lat > -60)
    
    area_zone_y1 = (was_zone * land_weight).sum(dim=['lat', 'lon'])
    area_gain = (zone_gain * land_weight).sum(dim=['lat', 'lon'])
    
    return (area_gain/area_zone_y1)*100.0

def get_gross_means(ds, var, y1, y2, zones, land_weight, land_frac):

    all_dfs = []
    for zone, zone_name in enumerate(zones):
        loss = calculate_gross_losses(ds[var], y1, y2, land_weight, land_frac, zone)
        gain = calculate_gross_gains(ds[var], y1, y2, land_weight, land_frac, zone)
    
        df = pd.DataFrame({'ensemble': loss.ensemble.values,
                           'prop_loss': loss.values*-1.0,
                          'prop_gain': gain.values})
        df['zone_name'] = zone_name
        all_dfs.append(df)
    gross_df = pd.concat(all_dfs, ignore_index=True)
    
    gross_means = (
        gross_df.groupby('zone_name')[['prop_loss', 'prop_gain']]
        .agg(['mean', 'std', lambda x: x.quantile(0.05), lambda x: x.quantile(0.95)])
    )
    gross_means.columns = ['_'.join(col) for col in gross_means.columns]
    gross_means = gross_means.rename(columns=lambda c: c.replace('<lambda_0>', 'p05').replace('<lambda_1>', 'p95')).reset_index()
    gross_means['year'] = y2
    return gross_means
    
def tie_rate(da, n_zones=16, ensemble_dim='ensemble'):
    """Fraction of cells where the top two zones are tied."""
    axis = da.get_axis_num(ensemble_dim)
    vals = np.moveaxis(da.values, axis, -1)      # ensemble last
    n = vals.shape[-1]

    flat = vals.reshape(-1, n)
    valid = ~np.isnan(flat).any(axis=1)
    flat = flat[valid].astype(int)

    tied = np.zeros(len(flat), dtype=bool)
    for i, row in enumerate(flat):
        counts = np.bincount(row, minlength=n_zones)   # always length n_zones
        top = np.sort(counts)[-2:]
        tied[i] = (top[-1] == top[-2]) and (top[-1] > 0)

    return 100 * tied.mean()
    
    
def zone_counts(classification, year, members, n_zones):
    """-> (n_zones, lat, lon) counts of members in each zone."""
    z = (classification
         .sel(year=year, ensemble=members)
         .transpose('ensemble', 'lat', 'lon')
         .values)
    counts = np.stack([(z == k).sum(axis=0) for k in range(n_zones)])
    nan_mask = np.isnan(z).any(axis=0)
    return counts, nan_mask


def pval_map(classification, year, smoothed_members, standard_members,
             n_zones=16, exact_threshold=5.0):
    """
    p-value per grid cell for H0: the two subsets draw zones from the same
    distribution.
 
    Uses Fisher exact where the table is 2 x 2 and expected counts are small
    (the chi2 asymptotic approximation is unreliable there); chi2 otherwise.
    Cells where only one zone is present -> p = 1.0 (perfect agreement).
    """
    cs, nan_s = zone_counts(classification, year, smoothed_members, n_zones)
    ct, nan_t = zone_counts(classification, year, standard_members, n_zones)
 
    nlat, nlon = cs.shape[1], cs.shape[2]
    pval = np.full((nlat, nlon), np.nan)
 
    for i in range(nlat):
        for j in range(nlon):
            if nan_s[i, j] or nan_t[i, j]:
                continue
 
            col = np.array([cs[:, i, j], ct[:, i, j]], dtype=float)  # (2, n_zones)
            col = col[:, col.sum(axis=0) > 0]                        # drop empty zones
 
            if col.shape[1] < 2:      # only one zone present -> no difference possible
                pval[i, j] = 1.0
                continue
 
            # expected counts under independence
            row_tot = col.sum(axis=1, keepdims=True)
            col_tot = col.sum(axis=0, keepdims=True)
            exp = row_tot * col_tot / col.sum()
 
            if col.shape[1] == 2 and exp.min() < exact_threshold:
                # small expected counts -> exact test
                _, p = stats.fisher_exact(col)
            else:
                # correction=False so this matches the 2x2 branch's convention
                _, p, _, _ = stats.chi2_contingency(col, correction=False)
 
            pval[i, j] = p
 
    return xr.DataArray(
        pval, dims=['lat', 'lon'],
        coords={'lat': classification.lat, 'lon': classification.lon},
        name='pval',
    )

def significant_area_fraction(pval, land_weight, land_frac, alpha=0.05):
    """
    Land-area-weighted fraction of land with p < alpha.
    Compare against alpha itself: under H0 you EXPECT ~alpha of area
    to be significant by chance.
    """
    sig = (pval < alpha).where(pval.notnull()).where(land_frac > 0.0).where(land_frac.lat > -60)
    sig_weight = sig*land_weight
    return float(sig_weight.sum(dim=['lat', 'lon']) / land_weight.sum(dim=['lat', 'lon']))

def split_diff(nchanges, baseline, members_a, members_b):
    """Probability difference between two subsets of members."""
    pa = (nchanges.sel(ensemble=members_a).num_changes
          > baseline.sel(ensemble=members_a).num_changes).mean(dim='ensemble')
    pb = (nchanges.sel(ensemble=members_b).num_changes
          > baseline.sel(ensemble=members_b).num_changes).mean(dim='ensemble')
    return pa - pb

def get_null_diff(nchanges, baseline, smoothed_members, n_perm=200):
    rng = np.random.default_rng(42)
    
    all_members = nchanges.ensemble.values
    n_a = len(smoothed_members)

    null_diffs = []
    for _ in range(n_perm):
        perm = rng.permutation(all_members)
        null_diffs.append(split_diff(nchanges, baseline, perm[:n_a], perm[n_a:]))

    return xr.concat(null_diffs, dim='perm')

def weighted_mad(d, land_weight, land_frac):
    """Land-area-weighted mean |difference|."""
    d = d.where(land_frac > 0.0).where(land_frac.lat > -60)
    return (np.abs(d) * land_weight).sum(dim=['lat', 'lon']) / land_weight.sum(dim=['lat', 'lon'])


def weighted_mean(d, land_weight, land_frac):
    """Land-area-weighted mean."""
    d = d.where(land_frac > 0.0).where(land_frac.lat > -60)
    return (d * land_weight).sum(dim=['lat', 'lon']) / land_weight.sum(dim=['lat', 'lon'])
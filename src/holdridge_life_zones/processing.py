"""Functions for general analysis"""

import numpy as np
import xarray as xr
import pandas as pd
from scipy.stats import linregress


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

def calculate_climate_slopes_pvals(ens_dat: xr.Dataset, transform: bool=True) -> tuple[xr.Dataset, xr.Dataset]:
    """Calculate climate slopes and p-values for an ensemble member

    Args:
        ens_dat (xr.Dataset): input dataset
        transform (bool, optional): whether or not to log-transform the data. Defaults to True.

    Returns:
        tuple[xr.Dataset, xr.Dataset]: slopes, pvalues
    """
    
    if transform:
        T_da = np.log2(xr.where(ens_dat.biotemperature >= 1e-6, ens_dat.biotemperature, 1e-6))
        P_da = np.log2(xr.where(ens_dat.precipitation >= 1e-6, ens_dat.precipitation, 1e-6))
        A_da = np.log2(xr.where(ens_dat.pet_ratio >= 1e-6, ens_dat.pet_ratio, 1e-6))
    else:
        T_da = ens_dat.biotemperature
        P_da = ens_dat.precipitation
        A_da = ens_dat.pet_ratio
    
    ds = xr.Dataset({
        "biotemperature": T_da,
        "precipitation": P_da,
        "aridity": A_da
    }).stack(z=("lat", "lon"))

    time_vals = ds.year

    slope_T, pval_T = compute_slope_and_pval(ds.biotemperature, time_vals)
    slope_T = slope_T.unstack('z')
    pval_T = pval_T.unstack('z')

    slope_P, pval_P = compute_slope_and_pval(ds.precipitation, time_vals)
    slope_P = slope_P.unstack('z')
    pval_P = pval_P.unstack('z')

    slope_A, pval_A = compute_slope_and_pval(ds.aridity, time_vals)
    slope_A = slope_A.unstack('z')
    pval_A = pval_A.unstack('z')

    slope_ds = xr.Dataset({
        "biotemperature": slope_T,
        "precipitation": slope_P,
        "aridity": slope_A
    })
    pval_ds = xr.Dataset({
        "biotemperature": pval_T,
        "precipitation": pval_P,
        "aridity": pval_A
    })

    slope_ds = slope_ds.where(ens_dat.landfrac > 0.0)
    pval_ds = pval_ds.where(ens_dat.landfrac > 0.0)

    return slope_ds, pval_ds


def get_climate_trends(ens_dat: xr.Dataset) -> xr.Dataset:
    """Get climate, slopes, rate, and trends for a single ensemble member

    Args:
        ens_dat (xr.Dataset): input climate datset

    Returns:
        xr.Dataset: output dataset
    """
    
    slope_ds_T, pval_ds_T = calculate_climate_slopes_pvals(ens_dat)
    slope_ds, pval_ds = calculate_climate_slopes_pvals(ens_dat, transform=False)

    rate = np.sqrt(slope_ds_T['biotemperature']**2 + slope_ds_T['precipitation']**2 + slope_ds_T['aridity']**2)
    climate_trend = rate*(len(ens_dat.year))

    T_frac = (slope_ds_T['biotemperature']**2) / (rate**2)
    P_frac = (slope_ds_T['precipitation']**2) / (rate**2)
    A_frac = (slope_ds_T['aridity']**2) / (rate**2)

    trends_ds = xr.Dataset({
        "T_dir": slope_ds_T['biotemperature'] / rate,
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
    
    combined_ds = xr.merge([slope_ds, pval_ds, slope_ds_T, pval_ds_T, trends_ds])
    
    return combined_ds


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


def calculate_land_area_diffs(land_area_df):
    df_pivot = land_area_df.pivot(
        index=['zone_name', 'ensemble'],
        columns='period', 
        values='zone_area_km6'
    )
    df_diff = df_pivot.reset_index()
    df_diff['diff_future'] = df_diff['future'] - df_diff['contemporary']
    df_diff['diff_midcentury'] = df_diff['midcentury'] - df_diff['contemporary']
    
    df_diff['prop_future'] = df_diff['diff_future']/df_diff['contemporary']*100.0
    df_diff['prop_midcentury'] = df_diff['diff_midcentury']/df_diff['contemporary']*100.0

    noise = df_diff.groupby('zone_name')['contemporary'].std()
    df_diff['baseline_std'] = df_diff['zone_name'].map(noise)
    df_diff['std_midcentury'] = df_diff['prop_midcentury'] / df_diff['baseline_std']
    df_diff['std_future'] = df_diff['prop_future']  / df_diff['baseline_std']

    return df_diff
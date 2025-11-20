import xarray as xr
import os
import functools
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from scipy.stats import linregress
from collections import Counter
import pandas as pd

_TEMP_COLS =  ['#1C3899', '#356CB2', '#50ACCC', '#A2E5D7', '#E5EAA8', 
               '#CBB94A', '#A66B20', '#7E1902']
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
_TEMP_LIMITS = [0.375, 3, 6, 12, 24]
_TEMP_LIMITS_LAT = [0.567, 3.36, 6.72, 13.44, 26.89]

_LAT_ALT_DICT = {1: 0,
                 6: 2,
                 7: 3,
                 8: 4,
                 9: 5,
                 15: 10,
                 16: 11,
                 17: 12,
                 18: 13,
                 19: 14,
                 26: 20,
                 27: 21,
                 28: 22,
                 29: 23,
                 30: 24,
                 31: 25,
                 39: 32,
                 40: 33,
                 41: 34,
                 42: 35,
                 43: 36,
                 44: 37,
                 45: 38}

def preprocess(data_set: xr.Dataset, data_vars: list[str]) -> xr.Dataset:
    """Preprocesses an xarray Dataset by subsetting to specific variables - to be used on read-in

    Args:
        data_set (xr.Dataset): input Dataset

    Returns:
        xr.Dataset: output Dataset
    """

    return data_set[data_vars]


def calculate_annual_mean(
    data_array: xr.DataArray, conversion_factor: float = None) -> xr.DataArray:
    """Calculates annual mean of an input DataArray, applies a conversion factor if supplied

    Args:
        da (xr.DataArray): input DataArray
        conversion_factor (float): Conversion factor.

    Returns:
        xr.DataArray: output DataArray
    Raises:
        ValueError: Input must have a 'time' dimension.
    """
    if "time" not in data_array.dims:
        raise ValueError("Input must have a 'time' dimension.")

    if conversion_factor is not None:
        data_array = data_array*conversion_factor
        
    months = data_array["time.daysinmonth"]
        
    annual_mean = (months * data_array).groupby("time.year").sum()

    return annual_mean / 365.0

def calculate_annual_sum(
    data_array: xr.DataArray, conversion_factor: float = None) -> xr.DataArray:
    """Calculates annual mean of an input DataArray, applies a conversion factor if supplied

    Args:
        da (xr.DataArray): input DataArray
        conversion_factor (float): Conversion factor.

    Returns:
        xr.DataArray: output DataArray
    Raises:
        ValueError: Input must have a 'time' dimension.
    """
    if "time" not in data_array.dims:
        raise ValueError("Input must have a 'time' dimension.")

    if conversion_factor is not None:
        data_array = data_array*conversion_factor
        
    months = data_array["time.daysinmonth"]
    
    return (months * data_array).groupby("time.year").sum()

def area_mean(da: xr.DataArray, land_area: xr.DataArray, conversion_factor: float=None) -> xr.DataArray:
    """Calculates a global area-weighted mean of a global dataset

    Args:
        da (xr.DataArray): input data array
        land_area (xr.DataArray): land area data array
        conversion_factor (Optional, float): conversion factor, defaults to None

    Returns:
        xr.DataArray: output data array
    """

    # update conversion factor if need be
    land_area = land_area.where(~np.isnan(da))
    if conversion_factor is None:
        conversion_factor = 1 / land_area.sum(dim=["lat", "lon"]).values

    # weight by landarea
    area_weighted = land_area * da

    # calculate area mean
    weighted_mean = conversion_factor * area_weighted.sum(dim=["lat", "lon"])

    return weighted_mean

def compute_biotemperature(temp_C: xr.DataArray) -> xr.DataArray:
    """Computes biotemperature from input temperature

    Args:
        temp_C (xr.DataArray): temperature [degrees C]

    Returns:
        xr.DataArray: biotemperature [degrees C]
    """
    
    # clip temperatures between 0 and 30 °C
    temp_bio = xr.where(temp_C >= 30, 30, temp_C)
    temp_bio = xr.where(temp_bio <= 0, 0, temp_bio)
    biotemperature = calculate_annual_mean(temp_bio)
    biotemperature.name = "biotemperature"
    biotemperature.attrs["units"] = "°C"
    
    return biotemperature
    
def compute_sealevel_biotemp(temp_C: xr.DataArray, 
                             elevation: xr.DataArray) -> xr.DataArray:
    
    """Caclulates sea-level biotemperature

    Args:
        biotemperature (xr.DataArray): temperature [degrees C]
        elevation (xr.DataArray): elevation [m]

    Returns:
        xr.DataArray: sea-level biotemperature [degrees C]
    """
    
    sealevel_temp = temp_C + 6.0*(elevation/1000.0)
    temp_bio = xr.where(sealevel_temp >= 30, 30, sealevel_temp)
    temp_bio = xr.where(temp_bio <= 0, 0, temp_bio)
    mean_sealevel_temp = calculate_annual_mean(temp_bio)
    mean_sealevel_temp.name = "sealevel_temp"
    mean_sealevel_temp.attrs["units"] = "°C"
    
    return mean_sealevel_temp

def compute_annual_precip(rain_kg_m2_s: xr.DataArray, snow_kg_m2_s: xr.DataArray) -> xr.DataArray:
    """Calculates annual precipitation in mm/yr

    Args:
        rain_kg_m2_s (xr.DataArray): rain [kg/m2/s]
        snow_kg_m2_s (xr.DataArray): snow [kg/m2/s]

    Returns:
        xr.DataArray: precipitation [mm/yr]
    """
    
    conversion_factor = 24 * 60 * 60 
    rain = calculate_annual_sum(rain_kg_m2_s, conversion_factor)  # mm/yr
    snow = calculate_annual_sum(snow_kg_m2_s, conversion_factor) # mm/yr
    precip = rain + snow
    precip.name = "precipitation"
    precip.attrs["units"] = "mm/year"
    return precip

def bin_values(da: xr.DataArray, bin_levels, bin_names) -> xr.DataArray:
    
    da_classified = xr.apply_ufunc(np.digitize, da, bin_levels)
    labels = np.array(bin_names)
    
    zones = xr.apply_ufunc(
        lambda i: labels[i],
        da_classified,
        vectorize=True,
        dask="parallelized",
        output_dtypes=[str]
    )
    
    return zones
    
def bin_biotemperature(biotemp_annual: xr.DataArray, frost_free: xr.DataArray) -> xr.Dataset:
    """Bin up biotemperature

    Args:
        biotemp_annual (xr.DataArray): biotemperature [degrees C]
        frost_free (xr.DataArray): frost-free area [0/1]

    Returns:
        xr.Dataset: binned biotemperature
    """
    bio_labels = ['alvar', 'alpine', 'subalpine', 'montane', 'premontane', 'basal']
    biotemp_zone = bin_values(biotemp_annual.load(), _TEMP_LIMITS, bio_labels)
    
    biotemp_zone = xr.where(
        (biotemp_zone == "premontane") & (~frost_free),
        "lower montane", biotemp_zone)
    
    biotemp_zone = xr.where(
        (biotemp_zone == "basal") & (~frost_free),
        "lower montane", biotemp_zone)
    
    bio_labels_final = ['alvar', 'alpine', 'subalpine', 'montane', 'lower montane', 
                    'premontane', 'basal']
    biotemp_zone.name = 'altitude_zone'
    zones_int = map_to_int(biotemp_zone.load(), bio_labels_final).to_dataset(name='altitude_zone_int')
    
    return xr.merge([biotemp_zone, zones_int])

def map_to_int(ds, labels):
    
    zone_map = {label: i for i, label in enumerate(labels)}
    zones = xr.apply_ufunc(
        lambda z: zone_map.get(z, -1),  # returns -1 if z not found (e.g., nan)
        ds,
        vectorize=True,
        dask="allowed",  # optional, if you're using dask
        output_dtypes=[int]
    )
    
    return zones

def bin_sealeveltemp(sealevel_temp: xr.DataArray, frost_free: xr.DataArray) -> xr.DataArray:
    """Bin up sea-level temperature 

    Args:
        sealevel_temp (xr.DataArray): sea-level biotemperature [degrees C]
        frost_free (xr.DataArray): frost-free area [0/1]

    Returns:
        xr.DataArray: latitude bins
    """
    #temp_bins = [1.68, 3.36, 6.72, 13.44, 26.89]
    #temp_bins = [1.5, 3, 6, 12, 24]
    temp_labels = ['polar', 'subpolar', 'boreal', 'cool temperate', 'subtropical', 'tropical']
    
    seatemp_loaded = sealevel_temp.load()
    seatemp_zone = bin_values(seatemp_loaded, _TEMP_LIMITS_LAT, temp_labels)

    seatemp_zone = xr.where(
        (seatemp_zone == "subtropical") & (~frost_free),
        "warm temperate",
        seatemp_zone)
    
    seatemp_zone = xr.where(
        (seatemp_zone == "tropical") & (~frost_free),
        "warm temperate",
        seatemp_zone)
    
    seatemp_zone.name = 'latitude_zone'

    temp_labels_final = ['polar', 'subpolar', 'boreal', 'cool temperate', 'warm temperate',
                         'subtropical', 'tropical']
    
    # map zone names to integers
    zones_int = map_to_int(seatemp_zone.load(), temp_labels_final).to_dataset(name='latitude_zone_int')

    return xr.merge([seatemp_zone, zones_int])

def bin_precip(precipitation: xr.DataArray) -> xr.Dataset:
    """Bin up precipitation

    Args:
        precipitation (xr.DataArray): annual precipitation [mm/yr]

    Returns:
        xr.Dataset: precipitation bins
    """
    precip_bins = [125, 250, 500, 1000, 2000, 4000, 8000]
    precip_labels = ['superarid', 'perarid', 'arid', 'semiarid', 'subhumid', 'humid',
                     'perhumid', 'superhumid']

    precip_loaded = precipitation.load()
    precip_zone = bin_values(precip_loaded, precip_bins, precip_labels)
    
    precip_zone.name = 'precip_zone'

    # map zone names to integers
    zones_int = map_to_int(precip_zone.load(), precip_labels).to_dataset(name='precip_zone_int')

    return xr.merge([precip_zone, zones_int])

def bin_aridity(pet_ratio: xr.DataArray) -> xr.Dataset:
    """Bin up aridity index

    Args:
        pet_ratio (xr.DataArray): annual pet ratio [unitless]

    Returns:
        xr.Dataset: aridity bins
    """
    pet_bins = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    pet_labels = ['superhumid', 'perhumid', 'humid', 'subhumid', 'semiarid', 'arid',
                     'perarid', 'superarid']
    
    pet_loaded = pet_ratio.load()
    pet_zone = bin_values(pet_loaded, pet_bins, pet_labels)
    
    pet_zone.name = 'pet_zone'

    # map zone names to integers
    zones_int = map_to_int(pet_zone.load(), pet_labels).to_dataset(name='pet_zone_int')

    return xr.merge([pet_zone, zones_int])

def get_frost_days(temp_C_hrly: xr.DataArray) -> xr.DataArray:
    tmin = temp_C_hrly.resample(time="1D").min()
    below_zero = (tmin < 0.0)*1.0
    return below_zero.groupby('time.year').sum().compute()

def bin_temperature_data(biotemperature, sealevel_temperature, frost_free):
    
    biozones = bin_biotemperature(biotemperature, frost_free)
    latzones = bin_sealeveltemp(sealevel_temperature, frost_free)
    biozones_correct = correct_biozones(biozones, latzones)

    return biozones_correct, latzones

def get_frost_free(frost_days: xr.DataArray, 
                   frost_days_thresh: float=0.5) -> xr.DataArray:

    return frost_days < frost_days_thresh

def get_rolling_data(da, rolling_time, start_year, end_year):

    new_start = int(start_year + rolling_time/2)
    new_end = int(end_year - rolling_time/2 + 1)
    
    da_rolling = da.rolling(year=rolling_time, center=True).mean().compute()
    da_rolling = da_rolling.sel(year=slice(new_start, new_end))
    
    return da_rolling

def get_holdridge_climate(ds, ds_hour, elevation):

    hourly_temp = ds_hour['TSA'] - 273.15
    frost_days = get_frost_days(hourly_temp)
    frost_days.name = 'frost_days'
    
    temp_C = ds.TSA - 273.15
    
    # calculate biotemperature and sea-level temperature
    biotemperature = compute_biotemperature(temp_C)
    sealevel_temp = compute_sealevel_biotemp(temp_C, elevation)
    mean_annual_temp = calculate_annual_mean(temp_C).to_dataset(name='tempC')
    
    # calculate annual precipitation
    precipitation = compute_annual_precip(ds.RAIN, ds.SNOW)
    
    # PET ratio
    pet_pm = get_penman_monteith_pet(ds)
    pet_annual = calculate_annual_sum(pet_pm)
    pet_annual.name = 'PET_pm'    
    
    pet_ratio_pm = pet_annual/precipitation
    pet_ratio_pm.name = 'pet_ratio_pm'
    
    pet_ratio_hold = (biotemperature*58.93)/precipitation
    pet_ratio_hold.name = 'pet_ratio_hold'
    
    elevation.name = 'elevation'
    
    return xr.merge([biotemperature, sealevel_temp, pet_ratio_pm,
                     pet_annual, pet_ratio_hold, precipitation, 
                     mean_annual_temp,
                     frost_days, elevation])

def get_squared_diff(da1, da2, lognorm=False):
    if lognorm:
        da1 = xr.where(da1 <= 1e-6, 1e-6, da1)
        da2 = xr.where(da2 <= 1e-6, 1e-6, da2)
        return (np.log2(da1) - np.log2(da2)) ** 2
    else:
        return (da1 - da2) ** 2

def euclidean_distance(pet_1, pet_2, biotemp_1, biotemp_2, precip_1, precip_2):
    
    pet_dist = get_squared_diff(pet_1, pet_2, lognorm=True)
    
    temp_dist = get_squared_diff(biotemp_1, biotemp_2, lognorm=True)
    
    precip_dist = get_squared_diff(precip_1, precip_2, lognorm=True)
    
    return np.sqrt(pet_dist + temp_dist + precip_dist)

def classify_holdridge(dat, holdridge_dat, pet_type='PM'):
    
    # grab data from holdridge data frame
    hold_pet = holdridge_dat['PET_ratio'].values
    hold_temp = holdridge_dat['biotemp'].values
    hold_precip = holdridge_dat['precip'].values
    
    # decide wether it is regional or latidinal zonation
    dat['region'] = xr.where(dat['altitude_zone'] == 'basal', 
                              dat['latitude_zone'], dat['altitude_zone'])
    dat['region_type'] = xr.where(dat['altitude_zone'] == 'basal', 
                              'latitudinal', 'altitudinal')
    
    # flatten so we can do this faster
    dat_flat = dat.stack(grid=('lat', 'lon'))

    # grab data
    if pet_type == 'PM':
        pet_vals = dat_flat['pet_ratio_pm'].values[:, np.newaxis]
    elif pet_type == 'Hold':
        pet_vals = dat_flat['pet_ratio_hold'].values[:, np.newaxis]
        
    biotemp_vals = dat_flat['biotemperature'].values[:, np.newaxis]
    precip_vals = dat_flat['precipitation'].values[:, np.newaxis]
    
    region_type = dat_flat['region_type'].astype(str).values.astype(str)
    latitude = region_type == 'latitudinal'
    altitude = region_type == 'altitudinal'
    
    frost_free = dat_flat['frost_days'].values

    # get euclidean distance
    euclid_dist = euclidean_distance(pet_vals, hold_pet, biotemp_vals, hold_temp,
                                     precip_vals, hold_precip)

    # find closest values
    best_idx = np.argmin(euclid_dist, axis=1)
    
    # get biomes, latitude, and longitude regions
    biome_labels = holdridge_dat['biome'].values[best_idx]
    region_labels_lat = holdridge_dat['latitude_region'].values[best_idx]
    region_labels_alt = holdridge_dat['altitude_region'].values[best_idx]
    lat_zone = holdridge_dat['latitude_zone'].values[best_idx]
    alt_zone = holdridge_dat['altitude_zone'].values[best_idx]
    
    is_sub_tropical = (lat_zone == 'warm temperate') & frost_free & latitude    
    is_premontane = (alt_zone == 'lower montane') & frost_free & altitude
    
    # create holdridge zone
    hzone = biome_labels.copy()
    hzone[latitude] = region_labels_lat[latitude]
    hzone[altitude] = region_labels_alt[altitude]
    
    # correct for frost free areas
    hzone[is_sub_tropical] = 'subtropical ' + biome_labels[is_sub_tropical]
    hzone[is_premontane] = 'premontane ' + biome_labels[is_premontane]
    
    holdridge_zone_da = xr.DataArray(
        hzone.reshape(dat['biotemperature'].shape),
        coords=dat['biotemperature'].coords,
        dims=dat['biotemperature'].dims,
        name='holdridge_zone'
    )
    biome_da = xr.DataArray(
        biome_labels.reshape(dat['biotemperature'].shape),
        coords=dat['biotemperature'].coords,
        dims=dat['biotemperature'].dims,
        name='biome'
    )

    return holdridge_zone_da, biome_da

def get_first_word(val):
    if isinstance(val, str):
        if len(val) > 0:
            return val.split()[0]
    return np.nan

def correct_biozones(biozones, latzones):
    same_zone = biozones.altitude_zone_int == latzones.latitude_zone_int
    biozones['altitude_zone'] = xr.where(same_zone, 'basal', biozones.altitude_zone)
    biozones['altitude_zone_int'] = xr.where(same_zone, 6, biozones.altitude_zone_int)
    
    return biozones

def plot_holdridge(dat, cols, labels, show_legend=False):
    
    temp_zone = xr.apply_ufunc(
        np.vectorize(get_first_word),
        dat.holdridge_zone,
        dask='allowed',
        output_dtypes=[str]
    )
    hatched_mask = temp_zone.isin(['alvar', 'alpine', 'subalpine', 'montane', 'lower montane'])

    figure, ax = plt.subplots(1, 1, figsize=(13, 6),
                                subplot_kw=dict(projection=ccrs.Robinson()),
                                layout="compressed")
    cmap = matplotlib.colors.ListedColormap(list(cols.values))
    ax.coastlines()
    ax.add_feature(
        cfeature.NaturalEarthFeature("physical", "ocean", "110m", facecolor="gainsboro")
    )
    pcm = ax.pcolormesh(
        dat.lon,
        dat.lat,
        dat.holdridge_int,
        transform=ccrs.PlateCarree(),
        shading="auto",
        cmap=cmap,
        vmin=-0.5,
        vmax=67.5
    )

    if show_legend:
        patches = [
            mpatches.Patch(color=cols[i], label=labels[i])
            for i in range(len(cols))
        ]
        ax.legend(
            handles=patches,
            loc='lower center',
            bbox_to_anchor=(1.5, -0.25),
            ncol=3,
            fontsize='small',
            title="Holdridge Life Zones",
            title_fontsize="medium")
    ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())
    
def plot_subzones(dat, cols, labels):
    

    figure, ax = plt.subplots(1, 1, figsize=(13, 6),
                                subplot_kw=dict(projection=ccrs.Robinson()),
                                layout="compressed")
    cmap = matplotlib.colors.ListedColormap(list(cols.values))
    ax.coastlines()
    ax.add_feature(
        cfeature.NaturalEarthFeature("physical", "ocean", "110m", facecolor="white")
    )
    pcm = ax.pcolormesh(
        dat.lon,
        dat.lat,
        dat,
        transform=ccrs.PlateCarree(),
        shading="auto",
        cmap=cmap,
        vmin=-0.5,
        vmax=16.5
    )

    patches = [
        mpatches.Patch(color=cols[i], label=labels[i])
        for i in range(len(cols))
    ]
    ax.legend(
        handles=patches,
        loc='lower center',
        bbox_to_anchor=(1.5, -0.25),
        ncol=3,
        fontsize='small',
        title="Holdridge Life Zones",
        title_fontsize="medium")
    ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    #ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())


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
    
def poly_eval(temp_C, coeffs):
    
    sat_vapor_press = 100*(coeffs[0] + temp_C*(coeffs[1] + temp_C*(coeffs[2] +                
        temp_C*(coeffs[3] + temp_C*(coeffs[4] + temp_C*(coeffs[5] + temp_C *(coeffs[6] +   
        temp_C*(coeffs[7] + temp_C*coeffs[8]))))))))
    
    return sat_vapor_press

def get_sat_vapor_press(temp_C):
    
    a_water = [6.11213476, 0.444007856, 0.143064234E-1, 0.264461437E-3,             
      0.305903558E-5, 0.196237241E-7, 0.892344772E-10, -0.373208410E-12,     
      0.209339997E-15]
    
    a_ice = [6.11123516, 0.503109514, 0.188369801E-1, 0.420547422E-3,
      0.614396778E-5, 0.602780717E-7, 0.387940929E-9, 0.149436277E-11,       
      0.262655803E-14]
    
    mask_water = (temp_C >= 0.0) & (temp_C <= 100.0)
    mask_ice = (temp_C >= -75.0) & (temp_C < 0.0)
    
    result = xr.full_like(temp_C, np.nan)
    
    result = result.where(~mask_water, poly_eval(temp_C, a_water))
    result = result.where(~mask_ice, poly_eval(temp_C, a_ice))
    
    return result

def get_vapor_pressure(RH, sat_vapor_pressure):
    return (RH/100)*sat_vapor_pressure

def get_net_radiation(ds):
    return ds.FLDS - ds.FIRE + ds.FSDS - ds.FSR

def get_penman_monteith_pet(ds_lnd):
    
    u2 = ds_lnd.U10*(4.87/(np.log(67.8*10 - 5.42)))
    
    gamma = 0.066  # Psychrometric constant [kPa/°C]
    
    # 2-m air temperature [degrees C]
    temp_C = ds_lnd.TSA - 273.15
    
    # saturation vapor pressure [Pa]
    esat = get_sat_vapor_press(temp_C)
    #esat = 0.6108*np.exp((17.27*temp_C)/(temp_C + 237.3))
    
    # actual vapor pressure [Pa]
    eact = get_vapor_pressure(ds_lnd.RH2M, esat)
    
    # convert to kPa
    esat_kpa = esat/1000.0
    eact_kpa = eact/1000.0
    
    # vapor pressure deficit [kPa]
    vpd = esat_kpa - eact_kpa
    
    # net radiation
    rn = get_net_radiation(ds_lnd)*86400/1e6 
    
    delta = (4098 * (esat_kpa)) / ((temp_C + 237.3)**2)
    
    numerator = (0.408 * delta * (rn - 0.0)) + (gamma * (900 / (temp_C + 273.15)) * u2 * vpd)
    denominator = delta + gamma * (1 + 0.34 * u2)
    
    return numerator / denominator


def get_normalized_palette(cols, levels):
    cmap = matplotlib.colors.ListedColormap(cols)
    norm = mcolors.BoundaryNorm(boundaries=levels, ncolors=cmap.N)
    return norm, cmap

def plot_biotemperature(dat):
    temp_levels = [0.0, 0.375, 0.75, 1.5, 3.0, 6.0, 12.0, 24.0, 30.0]
    norm, cmap = get_normalized_palette(_TEMP_COLS, temp_levels)
    figure, ax = plt.subplots(1, 1, figsize=(13, 6),
                            subplot_kw=dict(projection=ccrs.Robinson()),
                            layout="compressed")
    pcm = map_function(ax, dat, None, cmap=cmap, norm=norm)
    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="horizontal")
    cbar.set_label("Biotemperature (ºC)", size=12, fontweight="bold")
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

    bins = [0, 200, 400, 800, 1600, 3200, 6400, 7000]
    elev_cols = ['#379445', '#62BD4E', '#DAD346', '#D89D3B',
                '#C67335', '#A35B24', '#813F1B', '#D1D4D3']
    norm, cmap = get_normalized_palette(elev_cols, bins)
    figure, ax = plt.subplots(1, 1, figsize=(13, 6),
                            subplot_kw=dict(projection=ccrs.Robinson()),
                            layout="compressed")
    pcm = map_function(ax, data, None, cmap=cmap, norm=norm)
    cbar = figure.colorbar(pcm, ax=ax, shrink=0.5, orientation="vertical")
    cbar.set_label("Elevation (m)", size=12, fontweight="bold")
    
def get_hlz_classifications(clim_dat, holdridge_dat, holdridge_zones):
    
    years = np.unique(clim_dat.year)

    hlz_dat = []
    biome_dat = []
    for year in years:
        sub = clim_dat.sel(year=year)
        hlz_ds, biome = classify_holdridge(sub, holdridge_dat)
        biome_dat.append(biome)
        hlz_dat.append(hlz_ds)

    zones = xr.concat(hlz_dat, dim='year')
    biomes = xr.concat(biome_dat, dim='year')
    zones = zones.assign_coords(variable=("year", years))
    biomes = biomes.assign_coords(variable=("year", years))

    zones = zones.to_dataset(name='holdridge_zone')
    biomes = biomes.to_dataset(name='biome')

    zones_int = map_to_int(zones.holdridge_zone, holdridge_zones)
    zones_int = zones_int.to_dataset(name='holdridge_int')

    hlz_ds = xr.merge([zones, zones_int, biomes])
    hlz_ds = hlz_ds.where(clim_dat.landfrac > 0.0)

    return hlz_ds

def get_hlz_data(hlz_dir, rolling_time, average=False):

    if average:
        ds = xr.open_dataset(os.path.join(hlz_dir, f'hlz_average_r{rolling_time}.nc'))

    else:
        files = sorted([os.path.join(hlz_dir, f) for f in os.listdir(hlz_dir) if not f.endswith(f'_average_r{rolling_time}.nc') and f.endswith('.nc')])

        data_vars = ['holdridge_int', 'landmask']
        ds = xr.open_mfdataset(
            files,
            combine="nested",
            concat_dim="ensemble",
            preprocess=functools.partial(preprocess, data_vars=data_vars),
            parallel=True,
            autoclose=True,
        )
    
    ds = fix_premontane(ds)
        
    return ds

def sum_land_area(hlz_ds, variable, holdridge_zones):
    dat = []
    for i, zone in enumerate(holdridge_zones):
        sub = xr.where(hlz_ds[variable]== i, 1, 0)
        land_area = sub*hlz_ds['land_area']
        land_sum = land_area.sum(dim=['lat', 'lon']).to_dataset(name='zone_area')
        dat.append(land_sum)
    land_zones = xr.concat(dat, dim='zone_name')
    land_zones = land_zones.assign_coords(zone_name=("zone_name", holdridge_zones))

    return land_zones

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
    
def get_land_change(hzones_update, land_area, tstart, tend):
    slopes = []
    pvals = []
    for zone in hzones_update:
        sub = land_area.sel(zone_name=zone).sel(year=slice(tstart, tend)).zone_area
        time_vals = sub.year
        slope, pval = compute_slope_and_pval(sub, time_vals)
        slopes.append(slope)
        pvals.append(pval)
    slope_ds = xr.concat(slopes, dim='zone_name')
    pval_ds = xr.concat(pvals, dim='zone_name')

    return slope_ds, pval_ds
    
def slope_pval(y, t):
    mask = np.isfinite(y)
    if np.sum(mask) < 3:
        return np.nan, np.nan
    slope, _, _, pval, _ = linregress(t[mask], y[mask])
    return slope, pval

def compute_slope_and_pval(da, time_vals):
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
    
def fix_premontane(hlz_ens):
    hlz_ens['holdridge_int'] = xr.where(hlz_ens.holdridge_int == 53, 46,
                                        hlz_ens.holdridge_int)
    hlz_ens['holdridge_int'] = xr.where(hlz_ens.holdridge_int == 54, 47,
                                        hlz_ens.holdridge_int)
    hlz_ens['holdridge_int'] = xr.where(hlz_ens.holdridge_int == 55, 48,
                                        hlz_ens.holdridge_int)
    hlz_ens['holdridge_int'] = xr.where(hlz_ens.holdridge_int == 56, 49,
                                        hlz_ens.holdridge_int)
    hlz_ens['holdridge_int'] = xr.where(hlz_ens.holdridge_int == 57, 50,
                                        hlz_ens.holdridge_int)
    hlz_ens['holdridge_int'] = xr.where(hlz_ens.holdridge_int == 58, 51,
                                        hlz_ens.holdridge_int)
    hlz_ens['holdridge_int'] = xr.where(hlz_ens.holdridge_int == 59, 52,
                                        hlz_ens.holdridge_int)

    return hlz_ens

def fix_altitude(hlz_ens):
    for key in _LAT_ALT_DICT:
        hlz_ens['holdridge_int'] = xr.where(hlz_ens.holdridge_int == key, _LAT_ALT_DICT[key],
                                        hlz_ens.holdridge_int)
        
    return hlz_ens
        

def mode_and_confidence(values):
    """Return the mode and its confidence (fraction of total)."""
    values = values[~np.isnan(values)].astype(int)
    if len(values) == 0:
        return np.nan, np.nan
    mode_val, count = Counter(values).most_common(1)[0]
    confidence = count / len(values)
    return mode_val, confidence

def get_mode_and_confidence(da):
    mode_int, confidence = xr.apply_ufunc(
        mode_and_confidence,
        da.chunk(dict(ens=-1)),
        input_core_dims=[["ens"]],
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

def get_transition_matrix(ds, tstart, tend):
    
    ds_start = ds.sel(year=tstart).holdridge_int
    ds_end = ds.sel(year=tend).holdridge_int
    
    all_transitions = []
    ensembles = ds.ensemble.values
    for ens in ensembles:
        zstart = ds_start.sel(ensemble=ens).stack(grid=("lat", "lon")).values
        zend = ds_end.sel(ensemble=ens).stack(grid=("lat", "lon")).values
        
        mask = np.isfinite(zstart) & np.isfinite(zend)
        from_zones = zstart[mask].astype(int)
        to_zones = zend[mask].astype(int)
        
        df = pd.DataFrame({"source": from_zones, "target": to_zones})
        counts = df.value_counts().reset_index(name="value")
        counts['ensemble'] = ens
        all_transitions.append(counts)
        
    df_trans = pd.concat(all_transitions)
    
    df_trans["total_from_source"] = df_trans.groupby(["ensemble", "source"])["value"].transform("sum")
    df_trans["prob"] = df_trans["value"] / df_trans["total_from_source"]
    
    return df_trans

def get_transition_summary(df, holdridge_zones):
    
    zone_dict = {}
    for i, zone in enumerate(holdridge_zones):
        zone_dict[i] = zone
        
    summary = (
        df
        .groupby(["source", "target"])
        .agg(
            mean_prob=("prob", "mean"),
            std_prob=("prob", "std"),
            n_nonzero=("prob", lambda x: (x > 0).sum())
        )
        .reset_index()
    )
    
    most_common = summary.sort_values("mean_prob", ascending=False).groupby("source").head(1)
    
    summary["source_label"] = summary["source"].map(zone_dict)
    summary["target_label"] = summary["target"].map(zone_dict)

    most_common["source_label"] = most_common["source"].map(zone_dict)
    most_common["target_label"] = most_common["target"].map(zone_dict)
    
    return summary, most_common
    
    
def plot_zones(land_area_means, land_area_sds, zones, color_dict, name):
    
    mn_sub = land_area_means.where(land_area_means.zone_name.isin(zones), drop=True)
    sd_sub = land_area_sds.where(land_area_sds.zone_name.isin(zones), drop=True)
    mini_zones = mn_sub.zone_name.values
    
    plt.figure(figsize=(8, 5))
    
    for zone in mini_zones:
        sub_mn = mn_sub.sel(zone_name=zone)
        sub_sd = sd_sub.sel(zone_name=zone)
        if sub_mn.sum(dim='year') > 0.0:
            plt.fill_between(
                sub_mn.year,
                (sub_mn - sub_sd) / 1000,
                (sub_mn + sub_sd) / 1000,
                alpha=0.3, color=color_dict[zone]
            )
            plt.plot(sub_mn.year, sub_mn / 1000, label=zone, color=color_dict[zone])
    if len(mini_zones) > 1:
        plt.legend(loc='upper left', bbox_to_anchor=(1, 1))
    plt.title(name)
    plt.ylabel('Land Area (km$^2$x10$^3$)')
    plt.grid(
        True,
        which="both",
        axis="both",
        linestyle="--",
        linewidth=0.5,
        color="black",
        alpha=0.3,
    )
    plt.tight_layout()
    
def calculate_climate_slopes_pvals(ens_dat):
    
    T_log = np.log2(xr.where(ens_dat.biotemperature >= 0.1875, ens_dat.biotemperature, 0.1875))
    P_log = np.log2(xr.where(ens_dat.precipitation >= 62.5, ens_dat.precipitation, 62.5))
    A_log = np.log2(xr.where(ens_dat.pet_ratio_pm >= 0.125, ens_dat.pet_ratio_pm, 0.125))
    
    ds = xr.Dataset({
        "temperature": T_log,
        "precipitation": P_log,
        "aridity": A_log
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

    slope_ds = slope_ds.where(ens_dat.landmask == 1.0)
    pval_ds = pval_ds.where(ens_dat.landmask == 1.0)

    return slope_ds, pval_ds

def get_climate_dir_speed(ens_dat):
    
    slope_ds, pval_ds = calculate_climate_slopes_pvals(ens_dat)

    speed = np.sqrt(slope_ds['temperature']**2 + slope_ds['precipitation']**2 + slope_ds['aridity']**2)
    climate_trend = speed*(len(ens_dat.year))

    T_frac = (slope_ds['temperature']**2) / (speed**2)
    P_frac = (slope_ds['precipitation']**2) / (speed**2)
    A_frac = (slope_ds['aridity']**2) / (speed**2)

    trends_ds = xr.Dataset({
        "T_dir": slope_ds['temperature'] / speed,
        "P_dir": slope_ds['precipitation'] / speed,
        "A_dir": slope_ds['aridity'] / speed,
        "T_frac": T_frac,
        "P_frac": P_frac,
        "A_frac": A_frac,
        'total_speed': speed,
        'climate_trend': climate_trend
    })

    return slope_ds, pval_ds, trends_ds

def get_all_slopes_pvals(ds, tstart=2014, tend=2100):
    slope_dats = []
    pval_dats = []
    trends = []
    ensembles = ds.ensemble.values
    for ens in ensembles:
        ens_dat = ds.sel(ensemble=ens).sel(year=slice(tstart, tend))
        slope_ds, pval_ds, trends_ds = get_climate_dir_speed(ens_dat)
        slope_dats.append(slope_ds)
        pval_dats.append(pval_ds)
        trends.append(trends_ds)
        
    trend_dat = xr.concat(trends, dim='ensemble')
    trend_dat = trend_dat.assign_coords(ensemble=("ensemble", ensembles))
    slope_dat = xr.concat(slope_dats, dim='ensemble')
    slope_dat = slope_dat.assign_coords(ensemble=("ensemble", ensembles))
    pval_dat = xr.concat(pval_dats, dim='ensemble')
    pval_dat = pval_dat.assign_coords(ensemble=("ensemble", ensembles))
    
    return slope_dat, pval_dat, trend_dat

def get_collapsed_zones(hlz_ens, map_func):
    
    collapsed_zones = map_func(hlz_ens.holdridge_int.values)
    collapsed_zones_da = xr.DataArray(
        data=collapsed_zones,
        dims=hlz_ens.holdridge_int.dims,
        coords=hlz_ens.holdridge_int.coords,
        name="collapsed_zone"
    )
    
    return collapsed_zones_da

def get_land_change_df(slope_ds, num_years):
    trend = slope_ds*num_years
    mean_slope = trend.mean(dim='ensemble')
    sd_slope = trend.std(dim='ensemble')
    s2n = np.abs(mean_slope)/sd_slope
    emergence_yr = (2*sd_slope)/np.abs(mean_slope)

    da = pd.DataFrame({'zone_name': mean_slope.zone_name,
                       'slope_mean': mean_slope,
                       'slope_sd': sd_slope,
                       's2n': s2n,
                       'emergence_yr': emergence_yr})

    return da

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
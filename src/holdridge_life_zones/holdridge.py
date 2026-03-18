import xarray as xr
import os
import functools
import numpy as np
import dask
from scipy.stats import linregress
from collections import Counter
import pandas as pd
from scipy.spatial import cKDTree
import gc

_TEMP_LIMITS = [0.375, 3, 6, 12, 24]
_TEMP_LIMITS_LAT = [0.375, 3, 6, 12, 24] #[0.567, 3.36, 6.72, 13.44, 26.89]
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

def get_holdridge_climate(ds: xr.Dataset, elevation: xr.DataArray) -> xr.Dataset:
    """Process LENS datasets to calculate annual values needed to calculate Holdridge Life
    Zones

    Args:
        ds (xr.Dataset): LENS dataset, including variables TSA, RAIN, SNOW, U10, RH, 
            FLDS, FIRE, FSDS, FSR, PBOT, and PCO2 
        ds_frost (xr.Dataset): dataset with variable to calculate frost days
        elevation (xr.DataArray): elevation dataset [m]
        frost_temp_var (str, optional): variable used to calculate frost days on ds_frost 
            dataset. Defaults to 'TSA'.
        frost_frequency (str, optional): Frequency of ds_frost dataset. Defaults to 'hourly'.

    Returns:
        xr.Dataset: output dataset with required variables to calculate Holdridge Life Zones
    """
    
    tempC = ds.TSA - 273.15
    
    # calculate biotemperature, sea-level temperature, and MAT
    biotemperature = calculate_biotemperature(tempC)
    sealevel_temp = calculate_sealevel_biotemp(tempC, elevation)
    mean_annual_temp = calculate_annual_mean(tempC).to_dataset(name='tempC')
    
    # calculate annual precipitation
    precipitation = calculate_annual_precip(ds.RAIN, ds.SNOW)
    
    # PET
    pet_pm_hist = calculate_penman_monteith_pet(ds.U10, tempC, ds.RH2M, ds.FLDS, ds.FIRE,
                                           ds.FSDS, ds.FSR, ds.PBOT, ds.PCO2)
    pet_annual_hist = calculate_annual_sum(pet_pm_hist)
    pet_annual_hist.name = 'PET_pm_hist'
    
    pet_pm_co2 = calculate_penman_monteith_pet(ds.U10, tempC, ds.RH2M, ds.FLDS, ds.FIRE,
                                           ds.FSDS, ds.FSR, ds.PBOT, ds.PCO2, co2_fert=True)
    pet_annual_co2 = calculate_annual_sum(pet_pm_co2)
    pet_annual_co2.name = 'PET_pm_co2'   
    
    # Aridity index - three methods
    pet_ratio_pm_hist = pet_annual_hist/precipitation
    pet_ratio_pm_hist.name = 'pet_ratio_pm_hist'
    
    pet_ratio_pm_co2 = pet_annual_co2/precipitation
    pet_ratio_pm_co2.name = 'pet_ratio_pm_co2'
    
    elevation.name = 'elevation'
    
    return xr.merge([biotemperature, sealevel_temp, pet_ratio_pm_hist, pet_ratio_pm_co2,
                     pet_annual_hist, pet_annual_co2, precipitation, 
                     mean_annual_temp, elevation])

def get_frost_days(tempC: xr.DataArray, frequency: str='hourly') -> xr.DataArray:
    """Calculates annual frost days

    Args:
        tempC (xr.DataArray): temperature data array [degrees C]
        frequency (str, optional): time frequency of tempC array. Defaults to 'hourly'.

    Returns:
        xr.DataArray: annual frost days
    """
    # if frequency is hourly, get daily minimum temperature
    tempC = tempC.chunk({'ensemble': 2, 'time': 1000, 'lat': -1, 'lon': -1})
    if frequency == 'hourly':
        tmin = tempC.resample(time="1D").min()
    else:
        tmin = tempC
    tmin = tmin.chunk({'ensemble': 5, 'time': 365, 'lat': -1, 'lon': -1})
    
    # create mask of below zero and sum to get annual frost days
    below_zero = (tmin < 0.0)*1.0
    return below_zero.groupby('time.year').sum()

def calculate_biotemperature(temp_C: xr.DataArray) -> xr.DataArray:
    """Calculates biotemperature from input temperature

    Args:
        temp_C (xr.DataArray): temperature [degrees C]

    Returns:
        xr.DataArray: biotemperature [degrees C]
    """
    
    # clip temperatures between 0 and 30 °C
    temp_bio = xr.where(temp_C >= 30, 30, temp_C)
    temp_bio = xr.where(temp_bio <= 0, 0, temp_bio)
    
    # annual mean biotemperature
    biotemperature = calculate_annual_mean(temp_bio)
    biotemperature.name = "biotemperature"
    biotemperature.attrs["units"] = "°C"
    
    return biotemperature

def calculate_sealevel_biotemp(temp_C: xr.DataArray, 
                             elevation: xr.DataArray) -> xr.DataArray:
    
    """Caclulates sea-level biotemperature

    Args:
        biotemperature (xr.DataArray): temperature [degrees C]
        elevation (xr.DataArray): elevation [m]

    Returns:
        xr.DataArray: sea-level biotemperature [degrees C]
    """
    
    # calculate sealevel temperature based on input elevation and a mean lapse rate
    sealevel_temp = temp_C + 6.0*(elevation/1000.0)
    
    # calculate biotemperature from sealevel temperature
    mean_sealevel_temp = calculate_biotemperature(sealevel_temp)
    mean_sealevel_temp.name = "sealevel_temp"
    mean_sealevel_temp.attrs["units"] = "°C"
    
    return mean_sealevel_temp

def calculate_annual_precip(rain_kg_m2_s: xr.DataArray, snow_kg_m2_s: xr.DataArray) -> xr.DataArray:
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

def calculate_penman_monteith_pet(wind_10m: xr.DataArray, tempC: xr.DataArray,
                                  rh: xr.DataArray, flds: xr.DataArray, 
                                  fire: xr.DataArray, fsds: xr.DataArray,
                                  fsr: xr.DataArray, pbot: xr.DataArray,
                                  pco2: xr.DataArray, co2_fert=False,
                                  rs_slope=0.05) -> xr.DataArray:
    """Calculates PET based on the FAO Penman-Monteith method

    Args:
        wind_10m (xr.DataArray): 10-m wind speed [m/s]
        tempC (xr.DataArray): air temperature [degrees C]
        rh (xr.DataArray): relative humidity [%]
        flds (xr.DataArray): downward longwave radiation [W/m2]
        fire (xr.DataArray): upward longwave radiation [W/m2]
        fsds (xr.DataArray): downward shortwave radiation [W/m2]
        fsr (xr.DataArray): upward shortwave radiation [W/m2]

    Returns:
        xr.DataArray: potential evapotranspiration [mm]
    """
    
    GAMMA = 0.066  # Psychrometric constant [kPa/°C]
    
    # calculate 2-m wind speed [m/s]
    u2 = wind_10m*(4.87/(np.log(67.8*10 - 5.42)))
    
    # saturation vapor pressure [Pa]
    esat = calculate_sat_vapor_press(tempC)
    
    # actual vapor pressure [Pa]
    eact = calculate_vapor_pressure(rh, esat)
    
    # convert to kPa
    esat_kpa = esat/1000.0
    eact_kpa = eact/1000.0
    
    # vapor pressure deficit [kPa]
    vpd = esat_kpa - eact_kpa
    
    # net radiation [W/m2]
    rn = calculate_net_radiation(flds, fire, fsds, fsr)*86400/1e6 # convert to MJ/m2/day
    
    delta = (4098 * (esat_kpa)) / ((tempC + 237.3)**2)
    
    numerator = (0.408 * delta * (rn - 0.0)) + (GAMMA * (900 / (tempC + 273.15)) * u2 * vpd)
    if co2_fert:
        co2 = (pco2/pbot)*1E6
        #denominator = delta + GAMMA * (1 + u2*(0.34 + 2.4E-4*(co2 - 300)))
        denominator = delta + GAMMA * (1 + u2*(0.34 + (rs_slope/208)*(co2 - 300)))
    else:
        denominator = delta + GAMMA * (1 + 0.34 * u2)
    
    return numerator / denominator

def calculate_sat_vapor_press(tempC: xr.DataArray) -> xr.DataArray:
    """Calculate saturation vapor pressure [Pa] from input temperature [degC]

    Args:
        tempC (xr.DataArray): input temperature [degC]

    Returns:
        xr.DataArray: saturation vapor pressure [Pa]
    """
    
    # constants
    A_WATER = [6.11213476, 0.444007856, 0.143064234E-1, 0.264461437E-3,             
      0.305903558E-5, 0.196237241E-7, 0.892344772E-10, -0.373208410E-12,     
      0.209339997E-15]
    
    A_ICE = [6.11123516, 0.503109514, 0.188369801E-1, 0.420547422E-3,
      0.614396778E-5, 0.602780717E-7, 0.387940929E-9, 0.149436277E-11,       
      0.262655803E-14]
    
    mask_water = (tempC >= 0.0) & (tempC <= 100.0)
    mask_ice = (tempC >= -75.0) & (tempC < 0.0)
    
    esat = xr.full_like(tempC, np.nan)
    
    esat = esat.where(~mask_water, poly_eval(tempC, A_WATER))
    esat = esat.where(~mask_ice, poly_eval(tempC, A_ICE))
    
    return esat

def calculate_vapor_pressure(RH: xr.DataArray, sat_vapor_pressure: xr.DataArray) -> xr.DataArray:
    """Calculate vapor pressure [Pa]

    Args:
        RH (xr.DataArray): relative humidity [%]
        sat_vapor_pressure (xr.DataArray): saturation vapor pressure [Pa]

    Returns:
        xr.DataArray: vapor pressure [Pa]
    """
    return (RH/100)*sat_vapor_pressure

def calculate_net_radiation(flds: xr.DataArray, fire: xr.DataArray, fsds: xr.DataArray, 
                            fsr: xr.DataArray) -> xr.DataArray:
    """Calculates net radiation

    Args:
        flds (xr.DataArray): downward longwave radiation [W/m2]
        fire (xr.DataArray): upward longwave radiation [W/m2]
        fsds (xr.DataArray): downward shortwave radiation [W/m2]
        fsr (xr.DataArray): upward shortwave radiation[ W/m2]

    Returns:
        xr.DataArray: net radiation [W/m2]
    """
    return flds - fire + fsds - fsr

def poly_eval(tempC: xr.DataArray, coeffs: list[float]) -> xr.DataArray:
    """Helper function for calculating saturation vapor pressure

    Args:
        tempC (xr.DataArray): input temperature [degC]
        coeffs (list[float]): coefficients

    Returns:
        xr.DataArray: saturation vapor pressure [Pa]
    """
    
    esat = 100*(coeffs[0] + tempC*(coeffs[1] + tempC*(coeffs[2] +                
        tempC*(coeffs[3] + tempC*(coeffs[4] + tempC*(coeffs[5] + tempC*(coeffs[6] +   
        tempC*(coeffs[7] + tempC*coeffs[8]))))))))
    
    return esat

def calculate_annual_mean(
    data_array: xr.DataArray, conversion_factor: float=None) -> xr.DataArray:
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
    data_array: xr.DataArray, conversion_factor: float=None) -> xr.DataArray:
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

def calculate_area_means(ds: xr.DataArray, variables: list[str]) -> xr.DataArray:
    """Calculates area-weighted global means of an input list of variables

    Args:
        ds (xr.DataArray): input dataset
        variables (list[str]): list of variables

    Returns:
        xr.DataArray: output dataset
    """
    
    ds_out = xr.Dataset()
    for variable in variables:
        ds_out[f"{variable}_mean"] = area_mean(ds[variable], ds.land_area)
        
    return ds_out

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

def calculate_rolling_averages(clim_dat: xr.Dataset, rolling_time: int, start_year: int,
                               end_year: int, out_dir: str, ssp: str):
    """Calculate rolling averages for Holdridge Life Zone variables

    Args:
        clim_dat (xr.Dataset): dataset with necessary variables
        rolling_time (int): rolling average interval
        start_year (int): starting year
        end_year (int): ending year
        out_dir (str): output directory for files
        ssp (str): SSP scenario, for file naming
    """
    
    variables = ['biotemperature', 'frost_days', 'sealevel_temp', 'precipitation',
                 'pet_ratio_pm', 'pet_ratio_hold', 'PET_pm', 'tempC']
    for variable in variables:
        
        print(f"Processing {variable}...")
        
        if variable == 'frost_days':
            
            file_path = os.path.join(out_dir, f'frost_free_rolling_{ssp}.nc')
            if not os.path.exists(file_path):
                frost_days = get_rolling_data(clim_dat[variable], rolling_time, start_year,
                                            end_year)
                da = get_frost_free(frost_days)
                da.to_netcdf(file_path)
                del da, frost_days
            
            file_path = os.path.join(out_dir, f'frost_free_average_rolling_{ssp}.nc')
            if not os.path.exists(file_path):
                frost_days = get_rolling_data(clim_dat[variable], rolling_time, start_year,
                                            end_year)
                # calculate average frost-free as well
                frost_days_av = frost_days.mean(dim='ensemble')
                frost_free = get_frost_free(frost_days_av)
                frost_free.to_netcdf(file_path)
                del frost_days_av, frost_free, frost_days
        else:
            file_path = os.path.join(out_dir, f'{variable}_rolling_{ssp}.nc')
            if not os.path.exists(file_path):
                da = get_rolling_data(clim_dat[variable], rolling_time, start_year, end_year)
                da.to_netcdf(file_path)
                del da
        
        gc.collect()
        try:
            dask.array.core.clear_blit_cache()
        except Exception:
            pass

def get_rolling_data(da: xr.DataArray, rolling_time: int, start_year: int,
                     end_year: int) -> xr.DataArray:
    """Calculate rolling climate for an input data array and interval

    Args:
        da (xr.DataArray): input data array
        rolling_time (int): rolling time interval
        start_year (int): start year
        end_year (int): end year

    Returns:
        xr.DataArray: output data array
    """

    new_start = int(start_year + rolling_time/2)
    new_end = int(end_year - rolling_time/2 + 1)
    
    da_rolling = da.rolling(year=rolling_time, center=True).mean().compute()
    da_rolling = da_rolling.sel(year=slice(new_start, new_end))
    
    return da_rolling

def get_frost_free(frost_days: xr.DataArray, 
                   frost_days_thresh: float=0.5) -> xr.DataArray:
    """Calculates a frost-free mask from input frost days and a threshold

    Args:
        frost_days (xr.DataArray): input frost days
        frost_days_thresh (float, optional): Frost day threshold. Defaults to 0.5.

    Returns:
        xr.DataArray: output mask
    """

    return frost_days < frost_days_thresh

def bin_all_temperature_data(rolling_dir: str, biozone_dir: str, latzone_dir: str,
                             ssp: str):
    """Bin up temperature data across an ensemble for use in Holdridge Life Zone classification

    Args:
        rolling_dir (str): directory of rolling climate data
        biozone_dir (str): directory to write biotemperature zones
        latzone_dir (str): directory to write latidude zones
        ssp (str): SSP tag, for file naming
    """
    
    # read in datasets
    biotemp = xr.open_dataset(os.path.join(rolling_dir, f'biotemperature_rolling_{ssp}.nc'))
    sealevel_temp = xr.open_dataset(os.path.join(rolling_dir, f'sealevel_temp_rolling_{ssp}.nc'))
    frost_free = xr.open_dataset(os.path.join(rolling_dir, f'frost_free_rolling_{ssp}.nc'))
    
    # loop across ensembles to save memory
    ensembles = np.unique(biotemp.ensemble)
    for ens in ensembles:
        biozones, latzones = bin_temperature_data(biotemp.biotemperature.sel(ensemble=ens),
                                                  sealevel_temp.sealevel_temp.sel(ensemble=ens),
                                                  frost_free.frost_days.sel(ensemble=ens))
        
        biozones.to_netcdf(os.path.join(biozone_dir, f'biozones_rolling_{ens}_{ssp}.nc'))
        latzones.to_netcdf(os.path.join(latzone_dir, f'latzones_rolling_{ens}_{ssp}.nc'))
        
def bin_average_temperature_data(rolling_dir: str, biozone_dir: str, latzone_dir: str,
                             ssp: str):
    """Bin up temperature data across an ensemble for use in Holdridge Life Zone classification

    Args:
        rolling_dir (str): directory of rolling climate data
        biozone_dir (str): directory to write biotemperature zones
        latzone_dir (str): directory to write latidude zones
        ssp (str): SSP tag, for file naming
    """
    
    # read in datasets
    biotemp = xr.open_dataset(os.path.join(rolling_dir, f'biotemperature_rolling_{ssp}.nc'))
    sealevel_temp = xr.open_dataset(os.path.join(rolling_dir, f'sealevel_temp_rolling_{ssp}.nc'))
    frost_free_av = xr.open_dataset(os.path.join(rolling_dir,
                                                 f"frost_free_average_rolling_{ssp}.nc"))
    
    # take average
    biotemp_av = biotemp.biotemperature.mean(dim='ensemble')
    sealevel_temp_av = sealevel_temp.sealevel_temp.mean(dim='ensemble')
    
    # bin up temperature data
    biozones_av, latzones_av = bin_temperature_data(biotemp_av, sealevel_temp_av,
                                                    frost_free_av.frost_days)
    biozones_av.to_netcdf(os.path.join(biozone_dir,
                                   f'biozones_rolling_average_{ssp}.nc'))
    latzones_av.to_netcdf(os.path.join(latzone_dir,
                                   f'latzones_rolling_average_{ssp}.nc'))

def bin_temperature_data(biotemperature: xr.DataArray, sealevel_temperature: xr.DataArray, 
                         frost_free: xr.DataArray) -> tuple[xr.DataArray, xr.DataArray]:
    """_summBin up temperature data for an ensemble member for use in Holdridge Life Zone classification

    Args:
        biotemperature (xr.DataArray): biotemperature [degrees C]
        sealevel_temperature (xr.DataArray): sealevel biotemperature [degrees C]
        frost_free (xr.DataArray): frost-free mask

    Returns:
        tuple[xr.DataArray, xr.DataArray]: [biotemperature zones, latitudinal zones]
    """
    
    biozones = bin_biotemperature(biotemperature, frost_free)
    latzones = bin_sealeveltemp(sealevel_temperature, frost_free)
    #biozones_correct = correct_biozones(biozones, latzones)

    return biozones, latzones

def bin_biotemperature(biotemp_annual: xr.DataArray, frost_free: xr.DataArray) -> xr.Dataset:
    """Bin up biotemperature

    Args:
        biotemp_annual (xr.DataArray): biotemperature [degrees C]
        frost_free (xr.DataArray): frost-free area [0/1]

    Returns:
        xr.Dataset: binned biotemperature
    """
    # bio_labels = ['alvar', 'alpine', 'subalpine', 'montane', 'premontane', 'basal']
    bio_labels = ['polar', 'subpolar', 'boreal', 'cool temperate', 'subtropical', 'tropical']
    biotemp_zone = bin_values(biotemp_annual.load(), _TEMP_LIMITS, bio_labels)
    
    biotemp_zone = xr.where(
        (biotemp_zone == "subtropical") & (~frost_free),
        "warm temperate", biotemp_zone)
    
    biotemp_zone = xr.where(
        (biotemp_zone == "tropical") & (~frost_free),
        "warm temperate", biotemp_zone)
    
    bio_labels_final = ['polar', 'subpolar', 'boreal', 'cool temperate', 'warm temperate',
                         'subtropical', 'tropical']
    biotemp_zone.name = 'altitude_zone'
    zones_int = map_to_int(biotemp_zone.load(), bio_labels_final).to_dataset(name='altitude_zone_int')
    
    return xr.merge([biotemp_zone, zones_int])

def bin_sealeveltemp(sealevel_temp: xr.DataArray, frost_free: xr.DataArray) -> xr.DataArray:
    """Bin up sea-level temperature 

    Args:
        sealevel_temp (xr.DataArray): sea-level biotemperature [degrees C]
        frost_free (xr.DataArray): frost-free area [0/1]

    Returns:
        xr.DataArray: latitude bins
    """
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

def correct_biozones(biozones: xr.DataArray, latzones: xr.DataArray) -> xr.DataArray:
    """Correct biotemperature zonation depending on latitudinal zonation.
       If the latitude zone is equal to the biotemperature zone, the biotemperature
       zone is set to "basal"
    

    Args:
        biozones (xr.DataArray): input biotemperature zonation
        latzones (xr.DataArray): input latitudinal zonation

    Returns:
        xr.DataArray: corrected biotemperature zonation
    """
    same_zone = biozones.altitude_zone_int == latzones.latitude_zone_int
    biozones['altitude_zone'] = xr.where(same_zone, 'basal', biozones.altitude_zone)
    biozones['altitude_zone_int'] = xr.where(same_zone, 6, biozones.altitude_zone_int)
    
    return biozones

def bin_values(da: xr.DataArray, bin_levels: list[float], bin_names: list[str]) -> xr.DataArray:
    """Bin up values in an input data array according to input arrays

    Args:
        da (xr.DataArray): input data array
        bin_levels (list[int]): bin thresholds
        bin_names (list[str]): bin names

    Returns:
        xr.DataArray: output binned array
    """
    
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

def map_to_int(da: xr.DataArray, labels: list[str]) -> xr.DataArray:
    """Maps a string data array to an integer based on ordered input list

    Args:
        da (xr.DataArray): input string data array
        labels (list[str]): ordered list

    Returns:
        xr.DataArray: output integer array
    """
    
    zone_map = {label: i for i, label in enumerate(labels)}
    zones = xr.apply_ufunc(
        lambda z: zone_map.get(z, -1),  # returns -1 if z not found (e.g., nan)
        da,
        vectorize=True,
        dask="allowed",  # optional, if you're using dask
        output_dtypes=[int]
    )
    
    return zones

def map_zone(val, mapping):
    # If val in mapping, return mapped value, else keep original
    return mapping.get(val, val)

def classify_average_hlz(rolling_dir: str, holdridge_dat: pd.DataFrame,
                         supertropical_dat: pd.DataFrame,
                         holdridge_zones: list[str], latzone_dir: str, biozone_dir: str,
                         out_dir: str, ssp: str, pet_type='pm_co2'):
    """Classifies Holdridge Life Zones across an average dataset

    Args:
        rolling_dir (str): directory with rolling climate data
        holdridge_dat (pd.DataFrame): dataframe with HLZ hexagon centroid data
        holdridge_zones (list[str]): list of HLZ names
        latzone_dir (str): directory with latitudinal zonation data
        biozone_dir (str): directory with biotemperature zonation data
        out_dir (str): output directory to write files
        ssp (str): SSP scenario, for file naming
    """
    
    biotemp = xr.open_dataset(os.path.join(rolling_dir, f'biotemperature_rolling_{ssp}.nc'))
    pet_ratio_pm = xr.open_dataset(os.path.join(rolling_dir, f'pet_ratio_pm_rolling_{ssp}.nc'))
    pet_ratio_hold = xr.open_dataset(os.path.join(rolling_dir, f'pet_ratio_hold_rolling_{ssp}.nc'))
    precip = xr.open_dataset(os.path.join(rolling_dir, f'precipitation_rolling_{ssp}.nc'))
    tempc = xr.open_dataset(os.path.join(rolling_dir, f'tempC_rolling_{ssp}.nc'))
    frost_free = xr.open_dataset(os.path.join(rolling_dir, f'frost_free_average_rolling_{ssp}.nc'))
    latzones = xr.open_dataset(os.path.join(latzone_dir,
                                                f'latzones_rolling_average_{ssp}.nc'))
    biozones = xr.open_dataset(os.path.join(biozone_dir,
                                                f'biozones_rolling_average_{ssp}.nc'))
    pet_ratio_co2 = xr.open_dataset(os.path.join(rolling_dir, f'pet_ratio_pm_co2_rolling_{ssp}.nc'))
    
    biotemp_av = biotemp.mean(dim='ensemble')
    pet_rat_pm_av = pet_ratio_pm.mean(dim='ensemble')
    pet_rat_pm_co2_av = pet_ratio_co2.mean(dim='ensemble')
    pet_rat_hold_av = pet_ratio_hold.mean(dim='ensemble')
    precip_av = precip.mean(dim='ensemble')
    tempc_av = tempc.mean(dim='ensemble')
    
    
    clim_dat = xr.merge([biotemp_av, pet_rat_pm_av, pet_rat_hold_av,
                         pet_rat_pm_co2_av,
                         precip_av, tempc_av, frost_free, latzones,
                         biozones])
    hlz_ds = get_hlz_classification(clim_dat, holdridge_dat, supertropical_dat,
                                    holdridge_zones, pet_type=pet_type)
    hlz_ds.to_netcdf(os.path.join(out_dir, f'hlz_average_{ssp}.nc'))
    
def classify_all_hlz(rolling_dir: str, holdridge_dat: pd.DataFrame,
                     supertropical_dat: pd.DataFrame,
                     holdridge_zones: list[str], latzone_dir: str, biozone_dir: str,
                     out_dir: str, ssp: str, pet_type='pm_co2', average_precip=False):
    """Classifies Holdridge Life Zones across an entire ensemble dataset

    Args:
        rolling_dir (str): directory with rolling climate data
        holdridge_dat (pd.DataFrame): dataframe with HLZ hexagon centroid data
        holdridge_zones (list[str]): list of HLZ names
        latzone_dir (str): directory with latitudinal zonation data
        biozone_dir (str): directory with biotemperature zonation data
        out_dir (str): output directory to write files
        ssp (str): SSP scenario, for file naming
    """
    
    biotemp = xr.open_dataset(os.path.join(rolling_dir, f'biotemperature_rolling_{ssp}.nc'))
    pet_ratio_pm = xr.open_dataset(os.path.join(rolling_dir, f'pet_ratio_pm_rolling_{ssp}.nc'))
    pet_ratio_hold = xr.open_dataset(os.path.join(rolling_dir, f'pet_ratio_hold_rolling_{ssp}.nc'))
    precip = xr.open_dataset(os.path.join(rolling_dir, f'precipitation_rolling_{ssp}.nc'))
    tempc = xr.open_dataset(os.path.join(rolling_dir, f'tempC_rolling_{ssp}.nc'))
    frost_free = xr.open_dataset(os.path.join(rolling_dir, f'frost_free_rolling_{ssp}.nc'))
    pet_ratio_co2 = xr.open_dataset(os.path.join(rolling_dir, f'pet_ratio_pm_co2_rolling_{ssp}.nc'))
    
    if average_precip:
        pet_ratio_pm_av = pet_ratio_pm.mean(dim='ensemble')
        pet_rat_hold_av = pet_ratio_hold.mean(dim='ensemble')
        pet_ratio_co2_av = pet_ratio_co2.mean(dim='ensemble')
        precip_av = precip.mean(dim='ensemble')
    
    
    ensembles = np.unique(biotemp.ensemble)
    for ens in ensembles:
        latzones = xr.open_dataset(os.path.join(latzone_dir,
                                                f'latzones_rolling_{ens}_{ssp}.nc'))
        biozones = xr.open_dataset(os.path.join(biozone_dir,
                                                f'biozones_rolling_{ens}_{ssp}.nc'))
        
        if average_precip:
            clim_dat = xr.merge([biotemp.sel(ensemble=ens),
                                pet_ratio_pm_av,
                                pet_rat_hold_av,
                                pet_ratio_co2_av,
                                precip_av,
                                tempc.sel(ensemble=ens),
                                frost_free.sel(ensemble=ens),
                                latzones, biozones])
        else:
            clim_dat = xr.merge([biotemp.sel(ensemble=ens),
                    pet_ratio_pm.sel(ensemble=ens),
                    pet_ratio_hold.sel(ensemble=ens),
                    pet_ratio_co2.sel(ensemble=ens),
                    precip.sel(ensemble=ens),
                    tempc.sel(ensemble=ens),
                    frost_free.sel(ensemble=ens),
                    latzones, biozones])
    
        hlz_ds = get_hlz_classification(clim_dat, holdridge_dat, supertropical_dat, 
                                        holdridge_zones, pet_type=pet_type)
        hlz_ds.to_netcdf(os.path.join(out_dir, f'hlz_{ens}_{ssp}.nc'))
        
def get_hlz_classification(clim_dat: xr.Dataset, holdridge_dat: pd.DataFrame,
                           supertropical_dat: pd.DataFrame,
                            holdridge_zones: list[str],
                            pet_type='pm_co2') -> xr.Dataset:
    """Classify gridcells into Holdridge Life Zones for each year in a dataset

    Args:
        clim_dat (xr.Dataset): input climate data set
        holdridge_dat (pd.DataFrame): dataframe with HLZ hexagon centroid data
        holdridge_zones (list[str]): list of HLZ names

    Returns:
        xr.Dataset: HLZ classification dataset
    """
    
    # loop through each year in dataset and classify gridcells
    years = np.unique(clim_dat.year)
    hlz_dat = []
    for year in years:
        sub = clim_dat.sel(year=year)
        hlz_dat.append(classify_holdridge_hexagons(sub, holdridge_dat, supertropical_dat,
                                                   holdridge_zones, type='euclid',
                                                   pet_type=pet_type))
    zones = xr.concat(hlz_dat, dim='year')
    zones = zones.assign_coords(variable=("year", years))
    zones = zones.to_dataset(name='holdridge_zone')

    # create an integer array from the names
    zones_int = map_to_int(zones.holdridge_zone, holdridge_zones)
    zones_int = zones_int.to_dataset(name='holdridge_int')

    # merge into one dataset
    hlz_ds = xr.merge([zones, zones_int])
    hlz_ds = hlz_ds.where(clim_dat.landfrac > 0.0)
    
    if np.any(hlz_ds.holdridge_int.values == -1):
        raise ValueError("Error: -1 found in data array!")

    return hlz_ds

def classify_holdridge_hexagons(dat: xr.Dataset, holdridge_dat: pd.DataFrame,
                                supertropical_dat: pd.DataFrame,
                                holdridge_zones, type: str='euclid',
                                pet_type='pm_co2') -> xr.DataArray:
    """Classify Holdridge Life Zones for a set of gridcells

    Args:
        dat (xr.Dataset): input dataset
        holdridge_dat (pd.DataFrame): dataframe with HLZ hexagon centroid data
        holdridge_zones (list[str]): list of possible holdridge life zones
        type (str, optional): method to classify. defaults to 'euclid'

    Returns:
        xr.DataArray: holdridge life zones
    """
    
    zone_subsets = {
        z: holdridge_dat[holdridge_dat.latitude_zone == z].copy()
        for z in holdridge_dat.latitude_zone.unique()
    }
    zone_subsets["subtropical"] = zone_subsets["warm temperate"]
    
    # grab centroid data
    hold_pet = holdridge_dat['PET_ratio'].values
    hold_temp = holdridge_dat['biotemp'].values
    hold_precip = holdridge_dat['precip'].values
    
    # flatten grid for vectorized distance computation
    dat_flat = dat.stack(grid=('lat', 'lon'))
    if pet_type == 'pm':
        pet_vals = dat_flat['pet_ratio_pm'].values[:, np.newaxis]
    elif pet_type == 'pm_co2':
        pet_vals = dat_flat['pet_ratio_pm_co2'].values[:, np.newaxis]
    else:
        pet_vals = dat_flat['pet_ratio_hold'].values[:, np.newaxis]
        
    biotemp_vals = dat_flat['biotemperature'].values[:, np.newaxis]
    precip_vals = dat_flat['precipitation'].values[:, np.newaxis]
    tempc_arr = dat_flat['tempC'].values[:, np.newaxis]
    
    frost_free = dat_flat['frost_days'].values
    tempc_vals = dat_flat['tempC'].values
    
    # calculate euclidean distance
    euclid_dist = euclidean_distance(pet_vals, hold_pet, biotemp_vals, hold_temp,
                                        precip_vals, hold_precip)
    
    # assign closest centroid biome
    best_idx = np.argmin(euclid_dist, axis=1)
    
    # get biomes and latitude regions
    biome_labels = holdridge_dat['biome'].values[best_idx]
    region_labels_lat = holdridge_dat['latitude_region'].values[best_idx]
    lat_zone = holdridge_dat['latitude_zone'].values[best_idx]
    
    # get temperature region per gridcell
    region_vals = dat_flat['altitude_zone'].astype(str).values
    
    if type == 'by_zone':
        hzones = np.char.add(np.char.add(region_vals.astype(str), ' '),
                             biome_labels.astype(str))
        
        biotemp_flat = dat_flat['biotemperature'].values
        
        if pet_type == 'pm':
            pet_flat = dat_flat['pet_ratio_pm'].values
        elif pet_type == 'pm_co2':
            pet_flat = dat_flat['pet_ratio_pm_co2'].values
        else:
            pet_flat = dat_flat['pet_ratio_hold'].values
            
        precip_flat = dat_flat['precipitation'].values
        
        full_mask = ~np.isin(hzones, holdridge_zones)
        bad_region = region_vals[full_mask]
        all_regions = np.unique(bad_region)
        
        for region in np.unique(all_regions):
            mask = full_mask & (region_vals == region)
            bad_pet = pet_flat[mask][:, None]
            bad_temp = biotemp_flat[mask][:, None]
            bad_precip = precip_flat[mask][:, None]

            sub = zone_subsets[region]
            pet = sub['PET_ratio'].values
            temp = sub['biotemp'].values
            precip = sub['precip'].values

            dist = euclidean_distance(
                bad_pet, pet,
                bad_temp, temp,
                bad_precip, precip
            )
            idx = np.argmin(dist, axis=1)
            hzones[mask] = region + " " + sub['biome'].values[idx]
            
    else:
        # correct for frost free areas
        hzones = region_labels_lat.copy()
        is_sub_tropical = (lat_zone == 'warm temperate') & frost_free  
        hzones[is_sub_tropical] = 'subtropical ' + biome_labels[is_sub_tropical]
        
    # add this for new "no analog" climates
    is_super_tropical = (tempc_vals > 30.0)
    
    if len(is_super_tropical) > 0:
        hold_super_pet = supertropical_dat['PET_ratio'].values
        hold_super_temp = supertropical_dat['biotemp'].values
        hold_super_precip = supertropical_dat['precip'].values
        
        euclid_dist_super = euclidean_distance(
            pet_vals[is_super_tropical],
            hold_super_pet,
            tempc_arr[is_super_tropical],
            hold_super_temp,
            precip_vals[is_super_tropical],
            hold_super_precip
        )
        best_idx_super = np.argmin(euclid_dist_super, axis=1)
        region_labels_lat_super = supertropical_dat['latitude_region'].values[best_idx_super]
        hzones[is_super_tropical] = region_labels_lat_super
        
    holdridge_zone_da = xr.DataArray(
        hzones.reshape(dat['biotemperature'].shape),
        coords=dat['biotemperature'].coords,
        dims=dat['biotemperature'].dims,
        name='holdridge_zone'
    )

    return holdridge_zone_da

def euclidean_distance(pet_1: np.array, pet_2: np.array, biotemp_1: np.array,
                       biotemp_2: np.array, precip_1: np.array, precip_2: np.array) -> np.array:
    """Get the Euclidean distance of an input set of arrays
       Used to calculate Holdrige Life Zone classification

    Args:
        pet_1 (np.array): PET array 1
        pet_2 (np.array): PET array 2
        biotemp_1 (np.array): Biotemperature array 1
        biotemp_2 (np.array): Biotemperature array 2
        precip_1 (np.array): Precipitation array 1
        precip_2 (np.array): Precipitation array 2

    Returns:
        np.array: Output Euclidean distance
    """
    
    pet_dist = get_squared_diff(pet_1, pet_2, lognorm=True)
    
    temp_dist = get_squared_diff(biotemp_1, biotemp_2, lognorm=True)
    
    precip_dist = get_squared_diff(precip_1, precip_2, lognorm=True)
    
    return np.sqrt(pet_dist + temp_dist)

def get_squared_diff(da1: np.array, da2: np.array, lognorm: bool=False) -> np.array:
    """Get squared difference between two input arrays

    Args:
        da1 (np.array): array 1
        da2 (np.array): array 2
        lognorm (bool, optional): whether or not to take log2 of data first. Defaults to False.

    Returns:
        np.array: output squared difference
    """
    if lognorm:
        da1 = xr.where(da1 <= 1e-6, 1e-6, da1)
        da2 = xr.where(da2 <= 1e-6, 1e-6, da2)
        return (np.log2(da1) - np.log2(da2)) ** 2
    else:
        return (da1 - da2) ** 2
    
def read_hlz_data(hlz_dir: str, ssp: str, average: bool=False) -> xr.Dataset:
    """Read in HLZ classification data

    Args:
        hlz_dir (str): directory where files are located
        ssp (str): SSP scenario
        average (bool, optional): whether to get average dataset or not. Defaults to False.

    Returns:
        xr.Dataset: HLZ dataset
    """
    data_vars = ['holdridge_int', 'landmask']    
    
    # read in data
    if average:
        ds = xr.open_dataset(os.path.join(hlz_dir, f'hlz_average_{ssp}.nc'))
        ds = preprocess(ds, data_vars)
    else:
        files = [
                os.path.join(hlz_dir, f) 
                for f in os.listdir(hlz_dir)
                if f.endswith(f'_{ssp}.nc')
            ]
        ds = xr.open_mfdataset(
            sorted(files),
            combine="nested",
            concat_dim="ensemble",
            preprocess=functools.partial(preprocess, data_vars=data_vars),
            parallel=True,
            autoclose=True,
        )
        
    ds = fix_premontane(ds)

    return fix_altitude(ds)
    
def preprocess(data_set: xr.Dataset, data_vars: list[str]) -> xr.Dataset:
    """Preprocesses an xarray Dataset by subsetting to specific variables - to be used on read-in

    Args:
        data_set (xr.Dataset): input Dataset

    Returns:
        xr.Dataset: output Dataset
    """

    return data_set[data_vars]

def fix_premontane(hlz_ds: xr.Dataset) -> xr.Dataset:
    """Removes any 'premontane' indices from HLZ dataset classification

    Args:
        hlz_ds (xr.Dataset): HLZ classification dataset

    Returns:
        xr.Dataset: corrected HLZ classification dataset
    """
    hlz_ds['holdridge_int'] = xr.where(hlz_ds.holdridge_int == 53, 46,
                                        hlz_ds.holdridge_int)
    hlz_ds['holdridge_int'] = xr.where(hlz_ds.holdridge_int == 54, 47,
                                        hlz_ds.holdridge_int)
    hlz_ds['holdridge_int'] = xr.where(hlz_ds.holdridge_int == 55, 48,
                                        hlz_ds.holdridge_int)
    hlz_ds['holdridge_int'] = xr.where(hlz_ds.holdridge_int == 56, 49,
                                        hlz_ds.holdridge_int)
    hlz_ds['holdridge_int'] = xr.where(hlz_ds.holdridge_int == 57, 50,
                                        hlz_ds.holdridge_int)
    hlz_ds['holdridge_int'] = xr.where(hlz_ds.holdridge_int == 58, 51,
                                        hlz_ds.holdridge_int)
    hlz_ds['holdridge_int'] = xr.where(hlz_ds.holdridge_int == 59, 52,
                                        hlz_ds.holdridge_int)

    return hlz_ds

def fix_altitude(hlz_ds: xr.Dataset) -> xr.Dataset:
    """Updates all altitude zones to be the latitude zone - for consistency

    Args:
        hlz_ds (xr.Dataset): input dataset

    Returns:
        xr.Dataset: output dataset
    """
    for key in _LAT_ALT_DICT:
        hlz_ds['holdridge_int'] = xr.where(hlz_ds.holdridge_int == key, _LAT_ALT_DICT[key],
                                        hlz_ds.holdridge_int)
    return hlz_ds
        
def collapse_hlz_zones(hlz_ds: xr.Dataset, holdridge_zones: pd.DataFrame) -> xr.Dataset:
    """Collapse Holdridge Life Zones across an ensemble from 68 to 14

    Args:
        hlz_ds (xr.Dataset): input HLZ dataset
        holdridge_zones (pd.DataFrame): dataframe with way to map HLZ zones

    Returns:
        xr.Dataset: output data set
    """
    years = np.unique(hlz_ds.year)
    collapsed_das = []
    for year in years:
        collapsed_zones = get_collapsed_zones(hlz_ds.sel(year=year).load(),
                                                  holdridge_zones).to_dataset(name='collapsed_int')
        collapsed_das.append(collapsed_zones)
    collapsed_ds = xr.concat(collapsed_das, dim='year')

    return collapsed_ds

def get_collapsed_zones(hlz_ds: xr.Dataset, holdridge_zones: pd.DataFrame) -> xr.DataArray:
    """Collapse Holdridge Life Zones across an ensemble but for one year from 68 to 14

    Args:
        hlz_ds (xr.Dataset): input HLZ dataset
        holdridge_zones (pd.DataFrame): dataframe with way to map HLZ zones

    Returns:
        xr.DataArray: output data array
    """
    
    zone_map = dict(zip(holdridge_zones["h_index"],
                        holdridge_zones["collapsed_zone_index"]))
    
    collapsed_zones_da = xr.apply_ufunc(
        lambda x: zone_map.get(x, -1),
        hlz_ds.holdridge_int,
        vectorize=True,
        output_dtypes=[int]
    )
    collapsed_zones_da = collapsed_zones_da.where(hlz_ds.landfrac > 0)

    return collapsed_zones_da

def get_average_slopes_pvals(data_dir: str, ssp: str, out_dir: str, tstart: int=2000,
                         tend: int=2100):
    """Calculate climate space trends, slopes and p-values for an average dataset

    Args:
        data_dir (str): directory with climate data 
        ssp (str): SSP scenario
        out_dir (str): output data directory
        tstart (int, optional): start year for analysis. Defaults to 2000.
        tend (int, optional): end year for analysis. Defaults to 2100.
    """
    
    # climate data
    ds = xr.open_dataset(os.path.join(data_dir, f'lens_clim_dat_{ssp}.nc'))
    biotemp_av = ds.biotemperature.mean(dim='ensemble')
    precip_av = ds.precipitation.mean(dim='ensemble')
    pet_ratio_av = ds.pet_ratio_pm.mean(dim='ensemble')
    ds_av = xr.merge([biotemp_av, precip_av, pet_ratio_av]).sel(year=slice(tstart, tend))
    
    slope_ds, pval_ds, trends_ds, slope_ds_T, pval_ds_T = get_climate_dir_speed(ds_av)
    
    slope_ds.to_netcdf(os.path.join(out_dir, f'lens_slope_average_{ssp}.nc'))
    pval_ds.to_netcdf(os.path.join(out_dir, f'lens_pvals_average_{ssp}.nc'))
    trends_ds.to_netcdf(os.path.join(out_dir, f'lens_trends_average_{ssp}.nc'))
    slope_ds_T.to_netcdf(os.path.join(out_dir, f'lens_slope_T_average_{ssp}.nc'))
    pval_ds_T.to_netcdf(os.path.join(out_dir, f'lens_pvals_T_average_{ssp}.nc'))

def get_all_slopes_pvals(data_dir: str, ssp: str, out_dir: str, tstart: int=2000,
                         tend: int=2100, dtype='rolling'):
    """Calculate climate space trends, slopes and p-values for an ensemble

    Args:
        data_dir (str): directory with climate data 
        ssp (str): SSP scenario
        out_dir (str): output data directory
        tstart (int, optional): start year for analysis. Defaults to 2000.
        tend (int, optional): end year for analysis. Defaults to 2100.
    """
    
    # climate data
    if dtype == 'rolling':
        biotemp = xr.open_dataset(os.path.join(data_dir, f'biotemperature_rolling_{ssp}.nc'))
        precip = xr.open_dataset(os.path.join(data_dir, f'precipitation_rolling_{ssp}.nc'))
        arid = xr.open_dataset(os.path.join(data_dir, f'pet_ratio_pm_rolling_{ssp}.nc'))
        ds = xr.merge([biotemp, precip, arid])
    else:
        ds = xr.open_dataset(os.path.join(data_dir, f'lens_clim_{ssp}.nc'))
    
    slope_dats = []
    slope_dats_T = []
    pval_dats = []
    pval_dats_T = []
    trends = []
    ensembles = ds.ensemble.values
    for ens in ensembles:
        ens_dat = ds.sel(ensemble=ens).sel(year=slice(tstart, tend))
        slope_ds, pval_ds, trends_ds, slope_ds_T, pval_ds_T = get_climate_dir_speed(ens_dat)
        slope_dats.append(slope_ds)
        slope_dats_T.append(slope_ds_T)
        pval_dats.append(pval_ds)
        pval_dats_T.append(pval_ds_T)
        trends.append(trends_ds)
        
    trend_dat = xr.concat(trends, dim='ensemble')
    trend_dat = trend_dat.assign_coords(ensemble=("ensemble", ensembles))
    
    slope_dat = xr.concat(slope_dats, dim='ensemble')
    slope_dat = slope_dat.assign_coords(ensemble=("ensemble", ensembles))
    
    pval_dat = xr.concat(pval_dats, dim='ensemble')
    pval_dat = pval_dat.assign_coords(ensemble=("ensemble", ensembles))
    
    slope_dat_T = xr.concat(slope_dats_T, dim='ensemble')
    slope_dat_T = slope_dat_T.assign_coords(ensemble=("ensemble", ensembles))
    
    pval_dat_T = xr.concat(pval_dats_T, dim='ensemble')
    pval_dat_T = pval_dat_T.assign_coords(ensemble=("ensemble", ensembles))
    
    slope_dat.to_netcdf(os.path.join(out_dir, f'lens_slope_{ssp}_{dtype}_{tstart}_{tend}.nc'))
    pval_dat.to_netcdf(os.path.join(out_dir, f'lens_pvals_{ssp}_{dtype}_{tstart}_{tend}.nc'))
    trend_dat.to_netcdf(os.path.join(out_dir, f'lens_trends_{ssp}_{dtype}_{tstart}_{tend}.nc'))

    slope_dat_T.to_netcdf(os.path.join(out_dir, f'lens_slope_T_{ssp}_{dtype}_{tstart}_{tend}.nc'))
    pval_dat_T.to_netcdf(os.path.join(out_dir, f'lens_pvals_T_{ssp}_{dtype}_{tstart}_{tend}.nc'))
    
def get_climate_dir_speed(ens_dat: xr.Dataset) -> tuple[xr.Dataset, xr.Dataset, xr.Dataset, xr.Dataset]:
    """Get climate speed and trends for a single ensemble member

    Args:
        ens_dat (xr.Dataset): input climate datset

    Returns:
        tuple[xr.Dataset, xr.Dataset, xr.Dataset, xr.Dataset]: slopes, p-values, trends, 
        slopes for transformed variables, p-values for transformed variables
    """
    
    slope_ds_T, pval_ds_T = calculate_climate_slopes_pvals(ens_dat)
    slope_ds, pval_ds = calculate_climate_slopes_pvals(ens_dat, transform=False)

    speed = np.sqrt(slope_ds_T['temperature']**2 + slope_ds_T['precipitation']**2 + slope_ds_T['aridity']**2)
    climate_trend = speed*(len(ens_dat.year))

    T_frac = (slope_ds_T['temperature']**2) / (speed**2)
    P_frac = (slope_ds_T['precipitation']**2) / (speed**2)
    A_frac = (slope_ds_T['aridity']**2) / (speed**2)

    trends_ds = xr.Dataset({
        "T_dir": slope_ds_T['temperature'] / speed,
        "P_dir": slope_ds_T['precipitation'] / speed,
        "A_dir": slope_ds_T['aridity'] / speed,
        "T_frac": T_frac,
        "P_frac": P_frac,
        "A_frac": A_frac,
        'total_speed': speed,
        'climate_trend': climate_trend
    })

    return slope_ds, pval_ds, trends_ds, slope_ds_T, pval_ds_T

def calculate_climate_slopes_pvals(ens_dat: xr.Dataset, transform: bool=True) -> tuple[xr.Dataset, xr.Dataset]:
    """Calculate climate slopes and p-values for an ensemble member

    Args:
        ens_dat (xr.Dataset): input dataset
        transform (bool, optional): whether or not to log-transform the data. Defaults to True.

    Returns:
        tuple[xr.Dataset, xr.Dataset]: slopes, pvalues
    """
    
    if transform:
        T_da = np.log2(xr.where(ens_dat.biotemperature >= 0.1875, ens_dat.biotemperature, 0.1875))
        P_da = np.log2(xr.where(ens_dat.precipitation >= 62.5, ens_dat.precipitation, 62.5))
        A_da = np.log2(xr.where(ens_dat.pet_ratio_pm_co2 >= 0.125, ens_dat.pet_ratio_pm_co2, 0.125))
    else:
        T_da = ens_dat.biotemperature
        P_da = ens_dat.precipitation
        A_da = ens_dat.pet_ratio_pm
    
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

    slope_ds = slope_ds.where(ens_dat.landmask == 1.0)
    pval_ds = pval_ds.where(ens_dat.landmask == 1.0)

    return slope_ds, pval_ds

def compute_slope_and_pval(da: xr.DataArray, time_vals: xr.DataArray) -> tuple[xr.DataArray, xr.DataArray]:
    """Calculates slope and p-value for an input data array

    Args:
        da (xr.DataArray): data array
        time_vals (xr.DataArray): time values 

    Returns:
        tuple[xr.DataArray, xr.DataArray]: slope and p-values
    """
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

def slope_pval(y, t):
    mask = np.isfinite(y)
    if np.sum(mask) < 3:
        return np.nan, np.nan
    slope, _, _, pval, _ = linregress(t[mask], y[mask])
    return slope, pval

def sum_land_area(hlz_dir: str, ssp: str, collapsed: bool, average: bool,
                  variable: str, holdridge_zones: list[str], type='hold') -> xr.Dataset:
    """Sum up total land area per HLZ for an input dataset

    Args:
        hlz_dir (str): directory where dataset lives
        ssp (str): SSP scenario
        collapsed (bool): collapsed or not
        average (bool): average or not
        variable (str): variable name
        holdridge_zones (list[str]): life zone names

    Returns:
        xr.Dataset: output dataset
    """
    
    file = os.path.join(
        hlz_dir,
        f"hlz_{'average' if average else 'ens'}"
        f"{'_collapsed' if collapsed else ''}_{ssp}"
        f"{'_hold.nc' if type == 'hold' else '.nc'}"
        
    )

    hlz_ds = xr.open_dataset(file)
    dat = []
    for i, zone in enumerate(holdridge_zones):
        sub = xr.where(hlz_ds[variable] == i, 1, 0)
        land_area = sub*hlz_ds['land_area']
        land_sum = land_area.sum(dim=['lat', 'lon']).to_dataset(name='zone_area')
        dat.append(land_sum)
    land_zones = xr.concat(dat, dim='zone_name')
    land_zones = land_zones.assign_coords(zone_name=("zone_name", holdridge_zones))

    return land_zones

def get_land_area_df(ds, ssp, hist_y=1855, contemp_y: int=2000,
                     midcent_y=2050, future_y: int=2095):
    
    land_area_hist = ds.sel(year=hist_y)
    land_area_hist_df = land_area_hist['zone_area'].to_dataframe().reset_index()
    land_area_hist_df['period'] = 'historical'
    
    land_area_contemp = ds.sel(year=contemp_y)
    land_area_contemp_df = land_area_contemp['zone_area'].to_dataframe().reset_index()
    land_area_contemp_df['period'] = 'contemporary'
    
    land_area_midcent = ds.sel(year=midcent_y)
    land_area_midcent_df = land_area_midcent['zone_area'].to_dataframe().reset_index()
    land_area_midcent_df['period'] = f'midcentury-{ssp}'

    land_area_future = ds.sel(year=future_y)
    land_area_future_df = land_area_future['zone_area'].to_dataframe().reset_index()
    land_area_future_df['period'] = ssp

    land_area_df = pd.concat([land_area_hist_df, land_area_contemp_df, land_area_midcent_df,
                              land_area_future_df])
    land_area_df['zone_area_km6'] = land_area_df.zone_area/1E6
    
    land_area_means = land_area_df.groupby(['zone_name', 'period'])['zone_area_km6'].agg(
        mean='mean',
        std='std',
        p05=lambda x: x.quantile(0.05),
        p95=lambda x: x.quantile(0.95),
    ).reset_index()
    
    return land_area_df, land_area_means
    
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


def mode_and_confidence(values):
    """Return the mode and its confidence (fraction of total)."""
    values = values[~np.isnan(values)].astype(int)
    if len(values) == 0:
        return np.nan, np.nan
    mode_val, count = Counter(values).most_common(1)[0]
    confidence = count / len(values)
    return mode_val, confidence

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
    mode_int, confidence = xr.apply_ufunc(
        mode_and_confidence,
        da.chunk(dict(ensemble=-1)),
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

def get_transition_matrix(ds, variable, tstart, tend):
    
    ds_start = ds.sel(year=tstart)[variable]
    ds_end = ds.sel(year=tend)[variable]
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
            mean_prob_weighted=("prob_weighted", "mean"),
            std_prob_weighted=("prob_weighted", "std"),
            n_nonzero=("prob_weighted", lambda x: (x > 0).sum()),
            mean_area=("value_weighted", "mean"),
            std_area=("value_weighted", "std")
        )
        .reset_index()
    )
    
    most_common = summary.sort_values("mean_prob_weighted", ascending=False).groupby("source").head(1)
    
    summary["source_label"] = summary["source"].map(zone_dict)
    summary["target_label"] = summary["target"].map(zone_dict)

    most_common["source_label"] = most_common["source"].map(zone_dict)
    most_common["target_label"] = most_common["target"].map(zone_dict)
    
    return summary, most_common

def get_probability_of_change(ds, variable, y0, y1):
    
    z0 = ds[variable].sel(year=y0)
    z1 = ds[variable].sel(year=y1)

    # per-cell probability of no change across the ensemble
    p_same = (z0 == z1).mean('ensemble')
    p_same = p_same.where(ds.landfrac > 0.0)

    return 1 - p_same

def majority_fraction(x):
    """x is 1D array of zones for all ensemble members at one gridcell"""
    vals, counts = np.unique(x[~np.isnan(x)], return_counts=True)
    if len(counts) == 0:
        return np.nan
    return counts.max() / counts.sum()

def entropy_per_cell(z1):
    lat = z1.lat.values
    lon = z1.lon.values
    out = np.full((len(lat), len(lon)), np.nan)
    for i in range(len(lat)):
        for j in range(len(lon)):
            vals = z1[:, i, j].values
            vals = vals[~np.isnan(vals)]
            if vals.size == 0:
                continue
            # counts per unique target zone
            unique, counts = np.unique(vals, return_counts=True)
            p = counts / counts.sum()
            H = entropy(p, base=2)  # bits
            Hnorm = H / np.log2(len(unique)) if len(unique)>1 else 0
            out[i, j] = Hnorm
    return xr.DataArray(out, coords=[z1.lat, z1.lon], dims=['lat', 'lon'])

def classify_change(p_change, da_future, stable_thresh=0.8, agreement_thresh=0.7, entropy_thresh=0.5, complex=True, type='majority'):

    low_thresh = 1 - stable_thresh
    categories = xr.full_like(p_change, fill_value=-1, dtype=int)

    # stable p_change < 0.2
    categories = xr.where(p_change < low_thresh, 0, categories)

    # uncertain 0.2 to 0.8
    categories = xr.where((p_change >= low_thresh) &
                          (p_change <= stable_thresh), 1, categories)

    # likely change
    categories = xr.where(p_change > stable_thresh, 2, categories)

    if complex:
        if type == 'majority':
            p_majority = xr.apply_ufunc(
                majority_fraction,
                da_future,
                input_core_dims=[["ensemble"]],
                vectorize=True,
                dask="parallelized",
                output_dtypes=[float],
            )
            categories = xr.where((categories == 2) & 
                                  (p_majority < agreement_thresh), 3,
                                  categories)
        else:
            Hnorm = entropy_per_cell(da_future)
            categories = xr.where((categories == 2) & (Hnorm > entropy_thresh),
                                  3, categories)
        
        categories = categories.where(da_future.landfrac > 0.0)

    return categories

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

def get_climate_space_points(hlz_ens, var, lens_clim, slope_dat, trend_dat, biome_int, base_year, year):

    # select year for data
    hlz_ens_year = hlz_ens.sel(year=base_year)
    dat_year = lens_clim.sel(year=year)
    hlz_ens_y2 = hlz_ens.sel(year=year)
    
    # loop across ensembles
    ensembles = np.unique(hlz_ens.ensemble.values)
    data_frames = []
    for ensemble in ensembles:
        
        # subset to this ensemble only
        hlz_sub = hlz_ens_year.sel(ensemble=ensemble)
        hlz_sub_y2 = hlz_ens_y2.sel(ensemble=ensemble)
        dat_year_sub = dat_year.sel(ensemble=ensemble)
        slope_sub = slope_dat.sel(ensemble=ensemble)

        # mask to this biome
        mask = (hlz_sub[var] == biome_int)
        
        # get temperature, precip, and aridity data   
        hlz_y2 =   hlz_sub_y2[var].where(mask)   
        temp = dat_year_sub.biotemperature.where(mask)
        precip = dat_year_sub.precipitation.where(mask)
        arid = dat_year_sub.pet_ratio_pm.where(mask)
        temp_slope = slope_sub.temperature.where(mask)
        precip_slope = slope_sub.precipitation.where(mask)
        arid_slope = slope_sub.aridity.where(mask)
        s2n_temp = trend_dat.s2n_temp.where(mask)
        s2n_precip = trend_dat.s2n_precip.where(mask)
        s2n_arid = trend_dat.s2n_arid.where(mask)
        
        # bundle into dataset
        ds = xr.Dataset({
            "temp": temp,
            "precip": precip,
            "arid": arid,
            "temp_slope": temp_slope,
            "precip_slope": precip_slope,
            "arid_slope": arid_slope,
            "s2n_temp": s2n_temp,
            "s2n_precip": s2n_precip,
            "s2n_arid": s2n_arid,
            "hlz_y2": hlz_y2
        })
        
        # turn into data frame
        ds_stacked = ds.stack(p=("lat", "lon")).dropna("p")
        df = ds_stacked.to_dataframe().drop(columns=['lon', 'lat']).reset_index()
        df = df.drop(columns=['area', 'landmask', 'landfrac', 'land_area', 'time', 'variable'])
        df['ensemble'] = ensemble
        df['zone'] = biome_int
        
        # append to list
        data_frames.append(df)
        
    return pd.concat(data_frames)

def get_climate_space_points_2years(hlz_ens, var, lens_clim, slope_dat, trend_dat, biome_int, year1, year2):
    
    points_y1 = get_climate_space_points(hlz_ens, var, lens_clim, slope_dat, trend_dat, biome_int, year1, year1)
    points_y1['year'] = year1
    points_y2 = get_climate_space_points(hlz_ens, var, lens_clim, slope_dat, trend_dat, biome_int, year1, year2)
    points_y2['year'] = year2
    
    return pd.concat([points_y1, points_y2])


def get_all_clim_spaces(hlz_ens, var, lens_clim, slope_dat, trend_dat, biome_ints, year1, year2):
    
    data = []
    for biome_int in biome_ints:
        points_y1 = get_climate_space_points(hlz_ens, var, lens_clim, slope_dat, trend_dat, biome_int, year1, year1)
        points_y1['year'] = year1
        points_y2 = get_climate_space_points(hlz_ens, var, lens_clim, slope_dat, trend_dat, biome_int, year1, year2)
        points_y2['year'] = year2
        data.append(pd.concat([points_y1, points_y2]))
    
    return pd.concat(data)

def get_slope_means(ds_slope):
    
    precip_slope_mean = (ds_slope.precipitation).mean(dim='ensemble')
    biotemp_slope_mean = (ds_slope.temperature).mean(dim='ensemble')
    aridity_slope_mean = (ds_slope.aridity).mean(dim='ensemble')

    return biotemp_slope_mean, precip_slope_mean, aridity_slope_mean

def get_slope_sds(ds_slope):
    
    precip_slope_sd = (ds_slope.precipitation).std(dim='ensemble')
    biotemp_slope_sd = (ds_slope.temperature).std(dim='ensemble')
    aridity_slope_sd = (ds_slope.aridity).std(dim='ensemble')

    return biotemp_slope_sd, precip_slope_sd, aridity_slope_sd

def bundle_trend_data(slope_dat_245, slope_dat_370, slope_dat_585,
                     trend_dat_245, trend_dat_370, trend_dat_585):
    scenarios = ["ssp245", "ssp370", "ssp585"]

    mn = {
        "ssp245": get_slope_means(slope_dat_245),
        "ssp370": get_slope_means(slope_dat_370),
        "ssp585": get_slope_means(slope_dat_585),
    }
    
    sd = {
        "ssp245": get_slope_sds(slope_dat_245),
        "ssp370": get_slope_sds(slope_dat_370),
        "ssp585": get_slope_sds(slope_dat_585),
    }
    
    trend_mean = {
        "ssp245": trend_dat_245.climate_trend.mean(dim='ensemble'),
        "ssp370": trend_dat_370.climate_trend.mean(dim='ensemble'),
        "ssp585": trend_dat_585.climate_trend.mean(dim='ensemble'),
    }
    
    trend_sd = {
        "ssp245": trend_dat_245.climate_trend.std(dim='ensemble'),
        "ssp370": trend_dat_370.climate_trend.std(dim='ensemble'),
        "ssp585": trend_dat_585.climate_trend.std(dim='ensemble'),
    }
    
    ds = xr.Dataset(
        {
            "biotemp_mean": xr.concat([mn[s][0] for s in scenarios], dim="scenario"),
            "precip_mean": xr.concat([mn[s][1] for s in scenarios], dim="scenario"),
            "arid_mean": xr.concat([mn[s][2] for s in scenarios], dim="scenario"),
            "biotemp_sd": xr.concat([sd[s][0] for s in scenarios], dim="scenario"),
            "precip_sd": xr.concat([sd[s][1] for s in scenarios], dim="scenario"),
            "arid_sd": xr.concat([sd[s][2] for s in scenarios], dim="scenario"),
            "trend_mean": xr.concat([trend_mean[s] for s in scenarios], dim="scenario"),
            "trend_sd": xr.concat([trend_sd[s] for s in scenarios], dim="scenario"),
        },
        coords={"scenario": scenarios},
    )
    ds['s2n_trend'] = np.abs(ds.trend_mean)/ds.trend_sd
    ds['s2n_temp'] = np.abs(ds.biotemp_mean)/ds.biotemp_sd
    ds['abs_precip_trend'] = np.abs(ds.precip_mean)
    ds['abs_arid_trend'] = np.abs(ds.arid_mean)
    ds['s2n_precip'] = np.abs(ds.precip_mean)/ds.precip_sd
    ds['s2n_arid'] = np.abs(ds.arid_mean)/ds.arid_sd
    

    return ds

def calculate_fractions(trend_dat):
    T_frac = trend_dat.T_frac.mean(dim='ensemble').where(trend_dat.lat > -60)
    P_frac = trend_dat.P_frac.mean(dim='ensemble').where(trend_dat.lat > -60)
    A_frac = trend_dat.A_frac.mean(dim='ensemble').where(trend_dat.lat > -60)
    
    return T_frac, P_frac, A_frac

def sph2cart(lat, lon):
    """Convert lat/lon in degrees to 3D Cartesian coordinates on unit sphere."""
    lat_r = np.radians(lat)
    lon_r = np.radians(lon)
    x = np.cos(lat_r) * np.cos(lon_r)
    y = np.cos(lat_r) * np.sin(lon_r)
    z = np.sin(lat_r)
    return np.vstack((x, y, z)).T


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
    
    disp_da = xr.DataArray(displacement_km, coords=z0.coords,
                           dims=z0.dims, name="dist")
    return disp_da
    
def calc_migration_distance(hlz_ens, var, indices, max_distance_km=1000):
    ensembles = hlz_ens.ensemble.values
    change_dat = []
    for ens in ensembles:
        displacement_ds = compute_displacement(hlz_ens, var, ens, indices,
                                               max_distance_km=max_distance_km)
        change_dat.append(displacement_ds)
    disp_ens = xr.concat(change_dat, dim="ensemble")
    disp_ens = disp_ens.assign_coords(ensemble=hlz_ens.ensemble.values)
    
    return disp_ens

def get_average_climate_space_points(hlz_ens, average_slope, var, biome_ints):

    data_lists = []
    for biome_int in biome_ints:
        hlz_ens_year = hlz_ens.sel(year=2000)
        
        mask = (hlz_ens_year[var] == biome_int)
        temp_slope = average_slope.temperature.where(mask)
        precip_slope = average_slope.precipitation.where(mask)
        arid_slope = average_slope.aridity.where(mask)
        
        ds = xr.Dataset({
        "temp_slope": temp_slope,
        "precip_slope": precip_slope,
        "arid_slope": arid_slope,
        })
        ds_stacked = ds.stack(p=("lat", "lon")).dropna("p")
        df = ds_stacked.to_dataframe().drop(columns=['lon', 'lat']).reset_index()
        df = df.drop(columns=['area', 'landmask', 'landfrac', 'land_area', 'time', 'variable'])
        df['zone'] = biome_int
        data_lists.append(df)

    return pd.concat(data_lists)

def get_prob_exceedance_area(lens_clim, exceed_dat):
    
    land_weight = lens_clim.land_area.where(lens_clim.landfrac > 0)
    land_weight = land_weight.where(land_weight.lat > -60.0)
    total_area = land_weight.sum()

    dat = exceed_dat*land_weight
    dat = dat.chunk({'lat': 48, 'lon': 48, 'year': 50})
    dsum = dat.sum(dim=['lat', 'lon'])/total_area
    dsum_prop = dsum.mean(dim='ensemble')
    sd_prop = dsum.std(dim='ensemble')

    df = pd.DataFrame({'sum_exceed': dsum_prop,
                  'sd_exceed': sd_prop})
    df['year'] = dsum_prop.year.values

    return df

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

def get_number_of_persistent_changes(ds, var, start_year, min_years, years):
    n_changes_list = []
    for year in years:
        transient_da = ds[var].sel(year=slice(start_year, year))
        _, _, n_changes = last_persistent_metrics_ens(transient_da, min_years=min_years)
        n_changes['year'] = year
        n_changes_list.append(n_changes)
    nchange = xr.concat(n_changes_list, dim='year')
    
    return nchange.to_dataset(name='num_changes')

def get_baseline_changes(ds, var, start_year, end_year, min_years):
    baseline_da = ds[var].sel(year=slice(start_year, end_year))
    _, _, n_changes = last_persistent_metrics_ens(baseline_da, min_years=min_years)
    return n_changes.to_dataset(name='num_changes')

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
    
def subset_data(hlz_ds, plat, plon, site, SSP):
    sub_ds = hlz_ds.sel(lat=plat, method='nearest').sel(lon=plon, method='nearest')
    df = sub_ds.holdridge_int.drop_vars(['area', 'landfrac', 'land_area', 'time', 'landmask',
                                         'variable']).to_dataframe().reset_index()
    df['site'] = site
    df['SSP'] = SSP
    return df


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


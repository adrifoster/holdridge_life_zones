"""Helper functions for deriving various climate variables"""

import xarray as xr
import numpy as np

def get_frost_days(tempC: xr.DataArray, frequency: str='hourly') -> xr.DataArray:
    """Calculates annual frost days

    Args:
        tempC (xr.DataArray): temperature data array [degrees C]
        frequency (str, optional): time frequency of tempC array. Defaults to 'hourly'.

    Returns:
        xr.DataArray: annual frost days
    """
    # if frequency is hourly, get daily minimum temperature
    if frequency == 'hourly':
        tmin = tempC.resample(time="1D").min()
    else:
        tmin = tempC
    
    # create mask of below zero and sum to get annual frost days
    below_zero = (tmin < 0.0)*1.0
    return below_zero.groupby('time.year').sum()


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


def calculate_annual_mean(
    data_array: xr.DataArray, conversion_factor: float | None=None) -> xr.DataArray:
    """Calculates annual mean of an input DataArray, applies a conversion factor if supplied

    Args:
        da (xr.DataArray): input DataArray
        conversion_factor (float | None, optional): Conversion factor. Defaults to None.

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
    data_array: xr.DataArray, conversion_factor: float | None=None) -> xr.DataArray:
    """Calculates annual mean of an input DataArray, applies a conversion factor if supplied

    Args:
        da (xr.DataArray): input DataArray
        conversion_factor (float | None, optional): Conversion factor. Defaults to None.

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


def area_mean(da: xr.DataArray, land_area: xr.DataArray,
              conversion_factor: float | None=None) -> xr.DataArray:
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


def calculate_biotemperature(temp_C: xr.DataArray) -> xr.DataArray:
    """Calculates biotemperature from input temperature

    Args:
        temp_C (xr.DataArray): temperature [degrees C]

    Returns:
        xr.DataArray: biotemperature [degrees C]
    """
    
    # clip temperatures between 0 and 30 °C
    temp_bio = xr.where(temp_C >= 30.0, 30.0, temp_C)
    temp_bio = xr.where(temp_bio <= 0.0, 0.0, temp_bio)
    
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


def calculate_annual_precip(rain_kg_m2_s: xr.DataArray,
                            snow_kg_m2_s: xr.DataArray) -> xr.DataArray:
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


def calculate_penman_monteith_pet(wind_10m: xr.DataArray, tempC: xr.DataArray,
                                  rh: xr.DataArray, flds: xr.DataArray, 
                                  fire: xr.DataArray, fsds: xr.DataArray,
                                  fsr: xr.DataArray, pbot: xr.DataArray,
                                  pco2: xr.DataArray, co2_fert: bool=True,
                                  rs_slope: float=0.05) -> xr.DataArray:
    """Calculates PET based on the FAO Penman-Monteith method

    Args:
        wind_10m (xr.DataArray): 10-m wind speed [m/s]
        tempC (xr.DataArray): air temperature [degrees C]
        rh (xr.DataArray): relative humidity [%]
        flds (xr.DataArray): downward longwave radiation [W/m2]
        fire (xr.DataArray): upward longwave radiation [W/m2]
        fsds (xr.DataArray): downward shortwave radiation [W/m2]
        fsr (xr.DataArray): upward shortwave radiation [W/m2]
        pbot (xr.DataArray): 
        pco2 (xr.DataArray): 
        co2_fert (bool, optional): whether to adjust PET for CO2 fertilization. 
                                Defaults to True
        pco2 (float, optional): slope of stomatal resistance to CO2 concentration. 
                                Defaults to 0.05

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
        denominator = delta + GAMMA * (1 + u2*(0.34 + (rs_slope/208)*(co2 - 300)))
    else:
        denominator = delta + GAMMA * (1 + 0.34 * u2)
    
    return numerator / denominator

def get_holdridge_climate(ds: xr.Dataset, ds_hourly: xr.Dataset, 
                          elevation: xr.DataArray) -> xr.Dataset:
    """Process LENS datasets to calculate annual values needed to calculate Holdridge Life
    Zones

    Args:
        ds (xr.Dataset): LENS dataset, including variables TSA, RAIN, SNOW, U10, RH, 
            FLDS, FIRE, FSDS, FSR, PBOT, and PCO2 
        ds_frost (xr.Dataset): dataset with variable to calculate frost days
        elevation (xr.DataArray): elevation dataset [m]
        frost_temp_var (str, optional): variable used to calculate frost days on ds_frost 
            dataset. Defaults to 'TSA'.
        frost_frequency (str, optional): Frequency of ds_frost dataset. 
        Defaults to 'hourly'.

    Returns:
        xr.Dataset: output dataset with required variables to calculate Holdridge Life 
        Zones
    """
    
    # calculate frost days
    frost_temp = ds_hourly['TSA'] - 273.15
    frost_days = get_frost_days(frost_temp, frequency='hourly')
    frost_days.name = 'frost_days'
    
    tempC = ds.TSA - 273.15
    
    # calculate biotemperature, sea-level temperature, and MAT
    biotemperature = calculate_biotemperature(tempC)
    sealevel_temp = calculate_sealevel_biotemp(tempC, elevation)
    mean_annual_temp = calculate_annual_mean(tempC).to_dataset(name='tempC')
    
    # calculate annual precipitation
    precipitation = calculate_annual_precip(ds.RAIN, ds.SNOW)
       
    pet = calculate_penman_monteith_pet(ds.U10, tempC, ds.RH2M, ds.FLDS, ds.FIRE,
                                           ds.FSDS, ds.FSR, ds.PBOT, ds.PCO2, co2_fert=True)
    pet_annual = calculate_annual_sum(pet)
    pet_annual.name = 'PET'   
    
    # Aridity index
    pet_ratio = pet_annual/precipitation
    pet_ratio.name = 'pet_ratio'

    elevation.name = 'elevation'
    
    out_dat = xr.merge([biotemperature, sealevel_temp, pet_ratio, pet_annual,
                     precipitation, mean_annual_temp, elevation])
    
    return out_dat


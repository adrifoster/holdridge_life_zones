"""Helper functions for deriving various climate variables"""

import xarray as xr
import numpy as np
from holdridge_life_zones import utils

_TEMP_LIMITS = [0.375, 3, 6, 12, 24]


def get_frost_days(temp: xr.DataArray, frequency: str = "hourly") -> xr.DataArray:
    """Calculates annual frost days

    Args:
        temp (xr.DataArray): temperature data array [degrees C]
        frequency (str, optional): time frequency of tempC array. Defaults to 'hourly'.

    Returns:
        xr.DataArray: annual frost days
    """
    # if frequency is hourly, get daily minimum temperature
    if frequency == "hourly":
        tmin = temp.resample(time="1D").min()
    else:
        tmin = temp

    # create mask of below zero and sum to get annual frost days
    below_zero = (tmin < 0.0) * 1.0
    return below_zero.groupby("time.year").sum()


def get_frost_free(
    frost_days: xr.DataArray, frost_days_thresh: float = 0.5
) -> xr.DataArray:
    """Calculates a frost-free mask from input frost days and a threshold

    Args:
        frost_days (xr.DataArray): input frost days
        frost_days_thresh (float, optional): Frost day threshold. Defaults to 0.5.

    Returns:
        xr.DataArray: output mask
    """

    return frost_days < frost_days_thresh


def calculate_annual_mean(
    data_array: xr.DataArray, conversion_factor: float | None = None
) -> xr.DataArray:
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
        data_array = data_array * conversion_factor

    months = data_array["time.daysinmonth"]

    annual_mean = (months * data_array).groupby("time.year").sum()

    return annual_mean / 365.0


def calculate_annual_sum(
    data_array: xr.DataArray, conversion_factor: float | None = None
) -> xr.DataArray:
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
        data_array = data_array * conversion_factor

    months = data_array["time.daysinmonth"]

    return (months * data_array).groupby("time.year").sum()


def area_mean(
    da: xr.DataArray, land_area: xr.DataArray, conversion_factor: float | None = None
) -> xr.DataArray:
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


def calculate_biotemperature(temp: xr.DataArray, cap_both=True) -> xr.DataArray:
    """Calculates biotemperature from input temperature

    Args:
        temp (xr.DataArray): temperature [degrees C]

    Returns:
        xr.DataArray: biotemperature [degrees C]
    """

    # clip temperatures between 0 and 30 °C
    if cap_both:
        temp_bio = xr.where(temp >= 30.0, 30.0, temp)
    else:
        temp_bio = temp
    temp_bio = xr.where(temp_bio <= 0.0, 0.0, temp_bio)

    # annual mean biotemperature
    biotemperature = calculate_annual_mean(temp_bio)
    biotemperature.name = "biotemperature"
    biotemperature.attrs["units"] = "°C"

    return biotemperature


def calculate_sealevel_biotemp(
    temp: xr.DataArray, elevation: xr.DataArray
) -> xr.DataArray:
    """Caclulates sea-level biotemperature

    Args:
        biotemperature (xr.DataArray): temperature [degrees C]
        elevation (xr.DataArray): elevation [m]

    Returns:
        xr.DataArray: sea-level biotemperature [degrees C]
    """

    # calculate sealevel temperature based on input elevation and a mean lapse rate
    sealevel_temp = temp + 6.0 * (elevation / 1000.0)

    # calculate biotemperature from sealevel temperature
    mean_sealevel_temp = calculate_biotemperature(sealevel_temp)
    mean_sealevel_temp.name = "sealevel_temp"
    mean_sealevel_temp.attrs["units"] = "°C"

    return mean_sealevel_temp


def calculate_annual_precip(
    rain_kg_m2_s: xr.DataArray, snow_kg_m2_s: xr.DataArray
) -> xr.DataArray:
    """Calculates annual precipitation in mm/yr

    Args:
        rain_kg_m2_s (xr.DataArray): rain [kg/m2/s]
        snow_kg_m2_s (xr.DataArray): snow [kg/m2/s]

    Returns:
        xr.DataArray: precipitation [mm/yr]
    """

    conversion_factor = 24 * 60 * 60
    rain = calculate_annual_sum(rain_kg_m2_s, conversion_factor)  # mm/yr
    snow = calculate_annual_sum(snow_kg_m2_s, conversion_factor)  # mm/yr
    precip = rain + snow
    precip.name = "precipitation"
    precip.attrs["units"] = "mm/year"
    return precip


def poly_eval(temp: xr.DataArray, coeffs: list[float]) -> xr.DataArray:
    """Helper function for calculating saturation vapor pressure

    Args:
        temp (xr.DataArray): input temperature [degC]
        coeffs (list[float]): coefficients

    Returns:
        xr.DataArray: saturation vapor pressure [Pa]
    """

    esat = 100 * (
        coeffs[0]
        + temp
        * (
            coeffs[1]
            + temp
            * (
                coeffs[2]
                + temp
                * (
                    coeffs[3]
                    + temp
                    * (
                        coeffs[4]
                        + temp
                        * (
                            coeffs[5]
                            + temp
                            * (coeffs[6] + temp * (coeffs[7] + temp * coeffs[8]))
                        )
                    )
                )
            )
        )
    )

    return esat


def calculate_sat_vapor_press(temp: xr.DataArray) -> xr.DataArray:
    """Calculate saturation vapor pressure [Pa] from input temperature [degC]

    Args:
        tempC (xr.DataArray): input temperature [degC]

    Returns:
        xr.DataArray: saturation vapor pressure [Pa]
    """

    # constants
    _A_WATER = [
        6.11213476,
        0.444007856,
        0.143064234e-1,
        0.264461437e-3,
        0.305903558e-5,
        0.196237241e-7,
        0.892344772e-10,
        -0.373208410e-12,
        0.209339997e-15,
    ]

    _A_ICE = [
        6.11123516,
        0.503109514,
        0.188369801e-1,
        0.420547422e-3,
        0.614396778e-5,
        0.602780717e-7,
        0.387940929e-9,
        0.149436277e-11,
        0.262655803e-14,
    ]

    mask_water = (temp >= 0.0) & (temp <= 100.0)
    mask_ice = (temp >= -75.0) & (temp < 0.0)

    esat = xr.full_like(temp, np.nan)

    esat = esat.where(~mask_water, poly_eval(temp, _A_WATER))
    esat = esat.where(~mask_ice, poly_eval(temp, _A_ICE))

    return esat


def calculate_vapor_pressure(
    rel_hum: xr.DataArray, sat_vapor_pressure: xr.DataArray
) -> xr.DataArray:
    """Calculate vapor pressure [Pa]

    Args:
        rel_hum (xr.DataArray): relative humidity [%]
        sat_vapor_pressure (xr.DataArray): saturation vapor pressure [Pa]

    Returns:
        xr.DataArray: vapor pressure [Pa]
    """
    return (rel_hum / 100) * sat_vapor_pressure


def calculate_net_radiation(
    flds: xr.DataArray, fire: xr.DataArray, fsds: xr.DataArray, fsr: xr.DataArray
) -> xr.DataArray:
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


def calculate_penman_monteith_pet(
    wind_10m: xr.DataArray,
    temp: xr.DataArray,
    rh: xr.DataArray,
    g: xr.DataArray,
    flds: xr.DataArray,
    fire: xr.DataArray,
    fsds: xr.DataArray,
    fsr: xr.DataArray,
    pbot: xr.DataArray,
    pco2: xr.DataArray,
    co2_fert: bool = True,
    rs_slope: float = 0.05,
) -> xr.DataArray:
    """Calculates PET based on the FAO-56 Penman-Monteith method

    Args:
        wind_10m (xr.DataArray): 10-m wind speed [m/s]
        temp (xr.DataArray): air temperature [degrees C]
        rh (xr.DataArray): relative humidity [%]
        g (xr.DataArray): ground heat flux [W/m2]
        flds (xr.DataArray): downward longwave radiation [W/m2]
        fire (xr.DataArray): upward longwave radiation [W/m2]
        fsds (xr.DataArray): downward shortwave radiation [W/m2]
        fsr (xr.DataArray): upward shortwave radiation [W/m2]
        pbot (xr.DataArray): atmospheric pressure [Pa]
        pco2 (xr.DataArray): atmospheric partial pressure of CO2 [Pa]
        co2_fert (bool, optional): whether to adjust PET for CO2 fertilization.
                                Defaults to True
        rs_slope (float, optional): slope of stomatal resistance to CO2 concentration.
                                Defaults to 0.05

    Returns:
        xr.DataArray: potential evapotranspiration [mm]
    """

    _GAMMA = 0.066  # Psychrometric constant [kPa/°C]

    # calculate 2-m wind speed [m/s]
    u2 = wind_10m * (4.87 / (np.log(67.8 * 10 - 5.42)))

    # saturation vapor pressure [Pa]
    esat = calculate_sat_vapor_press(temp)

    # actual vapor pressure [Pa]
    eact = calculate_vapor_pressure(rh, esat)

    # convert to kPa
    esat_kpa = esat / 1000.0
    eact_kpa = eact / 1000.0

    # vapor pressure deficit [kPa]
    vpd = esat_kpa - eact_kpa

    # net radiation [W/m2]
    rn = (
        calculate_net_radiation(flds, fire, fsds, fsr) * 86400 / 1e6
    )  # convert to MJ/m2/day

    # ground heat flux
    g_mjm2 = g * 86400 / 1e6  # convert to MJ/m2/day

    delta = (4098 * (esat_kpa)) / ((temp + 237.3) ** 2)

    numerator = (0.408 * delta * (rn - g_mjm2)) + (
        _GAMMA * (900 / (temp + 273.15)) * u2 * vpd
    )
    if co2_fert:
        co2 = (pco2 / pbot) * 1e6  # [ppm CO2]
        denominator = delta + _GAMMA * (1 + u2 * (0.34 + (rs_slope / 208) * (co2 - 300)))
    else:
        denominator = delta + _GAMMA * (1 + 0.34 * u2)

    return numerator / denominator


def get_holdridge_climate(
    ds: xr.Dataset,
    ds_hourly: xr.Dataset,
    frost_temp_var: str = "TSA",
    frost_frequency: str = "hourly",
) -> xr.Dataset:
    """Process LENS datasets to calculate annual values needed to calculate Holdridge Life
    Zones

    Args:
        ds (xr.Dataset): LENS dataset, including variables TSA, RAIN, SNOW, U10, RH,
            FLDS, FIRE, FSDS, FSR, PBOT, and PCO2
        ds_frost (xr.Dataset): dataset with variable to calculate frost days
        frost_temp_var (str, optional): variable used to calculate frost days on ds_frost
            dataset. Defaults to 'TSA'.
        frost_frequency (str, optional): Frequency of ds_frost dataset.
        Defaults to 'hourly'.

    Returns:
        xr.Dataset: output dataset with required variables to calculate Holdridge Life
        Zones
    """

    # calculate frost days
    frost_temp = ds_hourly[frost_temp_var] - 273.15
    frost_days = get_frost_days(frost_temp, frequency=frost_frequency)
    frost_days.name = "frost_days"

    temp = ds.TSA - 273.15

    # calculate biotemperature and MAT
    biotemperature = calculate_biotemperature(temp)
    mean_annual_temp = calculate_annual_mean(temp).to_dataset(name="tempC")

    # calculate annual precipitation
    precipitation = calculate_annual_precip(ds.RAIN, ds.SNOW)

    # calculate PET
    pet = calculate_penman_monteith_pet(
        ds.U10,
        temp,
        ds.RH2M,
        ds.FGR,
        ds.FLDS,
        ds.FIRE,
        ds.FSDS,
        ds.FSR,
        ds.PBOT,
        ds.PCO2,
        co2_fert=True,
    )
    pet_annual = calculate_annual_sum(pet)
    pet_annual.name = "PET"

    # Aridity index
    pet_ratio = pet_annual / precipitation
    pet_ratio.name = "pet_ratio"

    out_dat = xr.merge(
        [
            frost_days,
            biotemperature,
            pet_ratio,
            pet_annual,
            precipitation,
            mean_annual_temp,
        ]
    )

    return out_dat


def get_rolling_data(
    da: xr.DataArray, rolling_time: int, start_year: int, end_year: int
) -> xr.DataArray:
    """Calculate rolling climate for an input data array and interval

    Args:
        da (xr.DataArray): input data array
        rolling_time (int): rolling time interval
        start_year (int): start year
        end_year (int): end year

    Returns:
        xr.DataArray: output data array
    """

    new_start = int(start_year + rolling_time / 2)
    new_end = int(end_year - rolling_time / 2 + 1)

    da_rolling = da.rolling(year=rolling_time, center=True).mean().compute()
    da_rolling = da_rolling.sel(year=slice(new_start, new_end))

    return da_rolling


def get_average_hlz_vars(lens_clim: xr.Dataset) -> xr.Dataset:
    """Average bioclimatic values across an ensemble

    Args:
        lens_clim (xr.Dataset): input dataset

    Returns:
        xr.Dataset: output average dataset
    """

    variables = ["biotemperature", "precipitation", "pet_ratio", "frost_days", "tempC"]
    average_dat = xr.Dataset()
    for variable in variables:
        average_dat[variable] = lens_clim[variable].mean(dim="ensemble")
    average_dat["frost_free"] = get_frost_free(average_dat.frost_days)

    return average_dat


def bin_values(
    da: xr.DataArray, bin_levels: list[float], bin_names: list[str]
) -> xr.DataArray:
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
        output_dtypes=[str],
    )

    return zones


def bin_altitude(biotemp_annual: xr.DataArray, frost_free: xr.DataArray) -> xr.Dataset:
    """Bin up biotemperature by altitudinal bins

    Args:
        biotemp_annual (xr.DataArray): biotemperature [degrees C]
        frost_free (xr.DataArray): frost-free area [0/1]

    Returns:
        xr.Dataset: altitude bins
    """

    bio_labels = [
        "polar",
        "subpolar",
        "boreal",
        "cool temperate",
        "subtropical",
        "tropical",
    ]
    biotemp_zone = bin_values(biotemp_annual.load(), _TEMP_LIMITS, bio_labels)

    biotemp_zone = xr.where(
        (biotemp_zone == "subtropical") & (~frost_free), "warm temperate", biotemp_zone
    )

    biotemp_zone = xr.where(
        (biotemp_zone == "tropical") & (~frost_free), "warm temperate", biotemp_zone
    )

    bio_labels_final = [
        "polar",
        "subpolar",
        "boreal",
        "cool temperate",
        "warm temperate",
        "subtropical",
        "tropical",
    ]
    biotemp_zone.name = "altitude_zone"
    zones_int = utils.map_to_int(biotemp_zone.load(), bio_labels_final).to_dataset(
        name="altitude_zone_int"
    )

    return xr.merge([biotemp_zone, zones_int])


def bin_latitude(
    biotemp_annual: xr.DataArray, frost_free: xr.DataArray
) -> xr.DataArray:
    """Bin up biotemperature by latitudinal bins

    Args:
        biotemp_annual (xr.DataArray): biotemperature [degrees C]
        frost_free (xr.DataArray): frost-free area [0/1]

    Returns:
        xr.DataArray: latitude bins
    """
    temp_labels = [
        "polar",
        "subpolar",
        "boreal",
        "cool temperate",
        "subtropical",
        "tropical",
    ]

    biotemp_loaded = biotemp_annual.load()
    temp_zone = bin_values(biotemp_loaded, _TEMP_LIMITS, temp_labels)

    temp_zone = xr.where(
        (temp_zone == "subtropical") & (~frost_free), "warm temperate", temp_zone
    )

    temp_zone = xr.where(
        (temp_zone == "tropical") & (~frost_free), "warm temperate", temp_zone
    )

    temp_zone.name = "latitude_zone"

    temp_labels_final = [
        "polar",
        "subpolar",
        "boreal",
        "cool temperate",
        "warm temperate",
        "subtropical",
        "tropical",
    ]

    # map zone names to integers
    zones_int = utils.map_to_int(temp_zone.load(), temp_labels_final).to_dataset(
        name="latitude_zone_int"
    )

    return xr.merge([temp_zone, zones_int])


def correct_biozones(altzones: xr.DataArray, latzones: xr.DataArray) -> xr.DataArray:
    """Correct biotemperature zonation depending on latitudinal zonation.
       If the latitude zone is equal to the biotemperature zone, the biotemperature
       zone is set to "basal"

    Args:
        altzones (xr.DataArray): input altitunial zonation
        latzones (xr.DataArray): input latitudinal zonation

    Returns:
        xr.DataArray: corrected biotemperature zonation
    """
    same_zone = altzones.altitude_zone_int == latzones.latitude_zone_int
    altzones["altitude_zone"] = xr.where(same_zone, "basal", altzones.altitude_zone)
    altzones["altitude_zone_int"] = xr.where(same_zone, 6, altzones.altitude_zone_int)

    return altzones

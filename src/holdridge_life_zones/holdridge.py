"""Helper functions for calculating Holdridge life zones"""

import xarray as xr
import numpy as np
import pandas as pd

from holdridge_life_zones import utils
from holdridge_life_zones import climate

def create_hlz_files(out_dir: Path, file_tag: str, holdridge_centroid_df: pd.DataFrame,
                     holdridge_dat: pd.DataFrame, holdridge_zones: list[str]):
    
    lens_clim_file = out_dir / f'climate_data_{file_tag}_rolling.nc'
    lens_clim = xr.open_dataset(lens_clim_file)

    # fully classified ensemble (original expanded zones)
    hlz_ds = classify_ensemble(lens_clim, holdridge_centroid_df, holdridge_zones)
    hlz_ds.to_netcdf(out_dir / f'hlz_ds_{file_tag}.nc')

    # aggregate zones
    hlz_agg = aggregate_zones(hlz_ds, holdridge_dat)
    hlz_agg.to_netcdf(out_dir / f'hlz_ds_agg_{file_tag}.nc')


def get_squared_diff(da1: np.array, da2: np.array, lognorm: bool = True,
                     weight: float = 1.0) -> np.array:
    """Get squared difference between two input arrays

    Args:
        da1 (np.array): array 1
        da2 (np.array): array 2
        lognorm (bool, optional): whether or not to take log2 of data first.
        Defaults to True.

    Returns:
        np.array: output squared difference
    """
    if lognorm:
        da1 = xr.where(da1 <= 1e-6, 1e-6, da1)
        da2 = xr.where(da2 <= 1e-6, 1e-6, da2)
        diff = np.log2(da1) - np.log2(da2)
    else:
        diff = da1 - da2
    return (diff ** 2) * weight


def euclidean_distance(
    arid_1: np.array,
    arid_2: np.array,
    biotemp_1: np.array,
    biotemp_2: np.array,
    precip_1: np.array,
    precip_2: np.array,
) -> np.array:
    """Get the Euclidean distance of an input set of arrays
       Used to calculate Holdrige Life Zone classification

    Args:
        arid_1 (np.array): aridity array 1
        arid_2 (np.array): aridity array 2
        biotemp_1 (np.array): biotemperature array 1
        biotemp_2 (np.array): biotemperature array 2
        precip_1 (np.array): precipitation array 1
        precip_2 (np.array): precipitation array 2

    Returns:
        np.array: Output Euclidean distance
    """

    pet_dist = get_squared_diff(arid_1, arid_2, lognorm=True)

    temp_dist = get_squared_diff(biotemp_1, biotemp_2, lognorm=True)

    precip_dist = get_squared_diff(precip_1, precip_2, lognorm=True)

    return np.sqrt(pet_dist + temp_dist + precip_dist)
    
def euclidean_distance_weighted(arid_1, arid_2, biotemp_1, biotemp_2, precip_1, precip_2, pet_weight=1.0):
    pet_dist = get_squared_diff(arid_1, arid_2, lognorm=True) * pet_weight
    temp_dist = get_squared_diff(biotemp_1, biotemp_2, lognorm=True)
    precip_dist = get_squared_diff(precip_1, precip_2, lognorm=True)

    return np.sqrt(pet_dist + temp_dist + precip_dist)


def get_closest_centroid(
    arid_flat, biotemp_flat, precip_flat, centroid_dat, hypertropical=False,
    weight=1.0
):
    """Return the closest centroid"""

    if hypertropical:
        dat = centroid_dat[centroid_dat["latitude_zone"] == "hypertropical"].copy()
    else:
        dat = centroid_dat[centroid_dat["latitude_zone"] != "hypertropical"].copy()

    # grab centroid data
    hold_arid = dat["PET_ratio"].values
    hold_temp = dat["biotemp"].values
    hold_precip = dat["precip"].values

    # calculate euclidean distance
    euclid_dist = euclidean_distance_weighted(
        arid_flat, hold_arid, biotemp_flat, hold_temp, precip_flat, hold_precip, pet_weight=weight
    )

    # assign closest centroid biome
    best_idx = np.argmin(euclid_dist, axis=1)

    # get biomes and latitude regions from closest centroid
    biome_labels = dat["biome"].values[best_idx]
    lat_regions = dat["latitude_region"].values[best_idx]
    lat_zones = dat["latitude_zone"].values[best_idx]

    return biome_labels, lat_regions, lat_zones


def classify_holdridge_zones(
    ds: xr.Dataset, centroid_dat: pd.DataFrame, holdridge_zones: list[str],
    weight
) -> xr.DataArray:
    """Classify Holdridge Life Zones for a set of gridcells

    Args:
        ds (xr.Dataset): input dataset
        centroid_dat (pd.DataFrame): dataframe with HLZ hexagon centroid data
        holdridge_zones (list[str]): ordered list of holdridge zones

    Returns:
        xr.DataArray: holdridge life zones
    """
    
    # flatten grid for vectorized distance computation
    dat_flat = ds.stack(grid=("lat", "lon"))

    arid_flat = dat_flat["pet_ratio"].values[:, np.newaxis]
    biotemp_flat = dat_flat["biotemperature"].values[:, np.newaxis]
    precip_flat = dat_flat["precipitation"].values[:, np.newaxis]
    tempc_flat = dat_flat["tempC"].values[:, np.newaxis]
    frost_free_vals = dat_flat["frost_free"].values
    tempc_vals = dat_flat["tempC"].values

    # find closest holdridge centroid
    biome_labels, lat_regions, lat_zones = get_closest_centroid(
        arid_flat, biotemp_flat, precip_flat, centroid_dat
    )

    # correct for frost free areas
    hzones = np.array(lat_regions, dtype=object).ravel() 

    # subtropical when latitude zone is warm temperatue but no frost
    is_sub_tropical = (lat_zones == "warm temperate") & frost_free_vals
    hzones[is_sub_tropical] = "subtropical " + biome_labels[is_sub_tropical]

    # add this for new "no analog" climates
    is_hypertropical = tempc_vals > 30.0

    if len(is_hypertropical) > 0:

        # reclassify zones above 30 degrees biotemperature
        _, lat_regions_hyper, _ = get_closest_centroid(
            arid_flat[is_hypertropical],
            tempc_flat[is_hypertropical],
            precip_flat[is_hypertropical],
            centroid_dat,
            hypertropical=True,
            weight=weight,
        )
        hzones[is_hypertropical] = lat_regions_hyper

    holdridge_zones_da = xr.DataArray(
        hzones.reshape(ds["biotemperature"].shape),
        coords=ds["biotemperature"].coords,
        dims=ds["biotemperature"].dims,
        name="holdridge_zone",
    )
    
    # in centroids this is 'polar desert'
    hlz_zones = ['polar desert' if zone == 'arctic & alpine desert' else zone for zone in holdridge_zones]
    
    # turn into integer array because the strings are annoying to deal with
    holdridge_zones_int = utils.map_to_int(holdridge_zones_da, hlz_zones)

    return holdridge_zones_int.to_dataset(name="holdridge_zone")


def classify_ensemble(
    lens_clim: xr.Dataset,
    holdridge_centroids: pd.DataFrame,
    holdridge_zones: list[str],
    average_vars=None,
) -> xr.Dataset:
    """Classify gridcells into Holdridge Life Zones across an ensemble

    Args:
        lens_clim (xr.Dataset): input climate data set
        holdridge_centroids (pd.DataFrame): dataframe with HLZ hexagon centroid data
        holdridge_zones (list[str]): list of HLZ names

    Returns:
        xr.Dataset: HLZ classification dataset
    """

    # get average variables
    if average_vars is not None:
        average_var_dict = {}
        for var in average_vars:
            average_var_dict[var] = lens_clim[var].mean(dim="ensemble")
            if var == "biotemperature":
                average_var_dict["tempC"] = lens_clim["tempC"].mean(dim="ensemble")
                average_var_dict["frost_days"] = lens_clim["frost_days"].mean(
                    dim="ensemble"
                )
                average_var_dict["frost_free"] = climate.get_frost_free(
                    average_var_dict["frost_days"]
                )

    ensembles = lens_clim.ensemble.values
    hlz_dat = []
    for ens in ensembles:
        sub = lens_clim.sel(ensemble=ens)
        if average_vars is not None:
            for var in average_var_dict:
                sub[var] = average_var_dict[var]
        hlz_dat.append(
            get_hlz_classification(sub, holdridge_centroids, holdridge_zones)
        )
    return xr.concat(hlz_dat, dim="ensemble")


def get_hlz_classification(
    clim_dat: xr.Dataset, centroid_dat: pd.DataFrame, holdridge_zones: list[str]
) -> xr.Dataset:
    """Classify gridcells into Holdridge Life Zones for each year in a dataset

    Args:
        clim_dat (xr.Dataset): input climate data set
        centroid_dat (pd.DataFrame): dataframe with HLZ hexagon centroid data
        holdridge_zones (list[str]): list of HLZ names

    Returns:
        xr.Dataset: HLZ classification dataset
    """

    # loop through each year in dataset and classify gridcells
    years = np.unique(clim_dat.year)
    hlz_dat = []
    for year in years:
        sub = clim_dat.sel(year=year)
        hlz_dat.append(classify_holdridge_zones(sub, centroid_dat, holdridge_zones))

    # concat together and check for errors
    hlz_ds = xr.concat(hlz_dat, dim="year")
    hlz_ds = hlz_ds.assign_coords(variable=("year", years))
    hlz_ds = hlz_ds.where(clim_dat.landfrac > 0.0)

    if np.any(hlz_ds.holdridge_zone.values == -1):
       raise ValueError("Error: -1 found in data array!")

    return hlz_ds.drop_vars(["variable", "time"])


def aggregate_zones(hlz_ds: xr.Dataset, holdridge_dat: pd.DataFrame) -> xr.Dataset:
    """Aggregate Holdridge Life Zones across an ensemble

    Args:
        hlz_ds (xr.Dataset): input HLZ dataset
        holdridge_dat (pd.DataFrame): dataframe with way to map HLZ zones

    Returns:
        xr.Dataset: output data set
    """
    years = np.unique(hlz_ds.year)
    collapsed_das = []
    for year in years:
        collapsed_zones = get_aggregated_zones(
            hlz_ds.sel(year=year).load(), holdridge_dat
        ).to_dataset(name="holdridge_agg_zone")
        collapsed_das.append(collapsed_zones)
    collapsed_ds = xr.concat(collapsed_das, dim="year")

    return collapsed_ds


def get_aggregated_zones(
    hlz_ds: xr.Dataset, holdridge_dat: pd.DataFrame
) -> xr.DataArray:
    """Aggregate Holdridge Life Zones across an ensemble but for one year

    Args:
        hlz_ds (xr.Dataset): input HLZ dataset
        holdridge_dat (pd.DataFrame): dataframe with way to map HLZ zones

    Returns:
        xr.DataArray: output data array
    """

    zone_map = dict(
        zip(holdridge_dat["holdridge_zone_index"], holdridge_dat["aggregated_zone_index"])
    )

    collapsed_zones_da = xr.apply_ufunc(
        lambda x: zone_map.get(x, -1),
        hlz_ds.holdridge_zone,
        vectorize=True,
        output_dtypes=[int],
    )
    collapsed_zones_da = collapsed_zones_da.where(hlz_ds.landfrac > 0)

    return collapsed_zones_da

"""Methods for reading and processing CESM2 LENS data"""

import os
from pathlib import Path
import glob
import functools
import xarray as xr
import pandas as pd
import numpy as np
import xesmf as xe
from .config import get_tape, get_top_dir, get_hist_member

_YEAR_SSP_FIRST = 2015

def get_ensemble_df(ensembles=None):
    
    tsa_dir = Path(f"{get_top_dir('BSSP370')}/lnd/proc/tseries/month_1/TSA")
    files = sorted([file for file in tsa_dir.iterdir() if file.is_file()])

    type = [str(file).split('.')[2].replace('BHIST', '').replace('BSSP370', '') for file in files]
    ensemble = [str(file).split('.')[4] + '.' + str(file).split('.')[5] for file in files]
    df = pd.DataFrame({
        'ensemble': ensemble,
        'type': type,
    }).drop_duplicates().reset_index()
        
    if ensembles is not None:
        df = df[df.ensemble.isin(ensembles)].copy()
    
    return df

def get_all_lens2_ensembles(ssp: str = "BSSP370") -> list[str]:
    """Returns list of all ensemble strings for requested SSP scenario

    Args:
        ssp (str, optional): SSP scenario. Defaults to 'BSSP370'.

    Returns:
        list[str]: list of all ensemble strings for requested SSP scenario
    """
    base_dir = get_top_dir(ssp)
    if ssp == "BSSP245":
        top_dir = os.path.join(base_dir)
    else:
        top_dir = os.path.join(base_dir, "lnd/proc/tseries/month_1/TSA")

    files = sorted(os.listdir(top_dir))
    files = np.array(files)
    if ssp == "BSSP245":
        ens = [f.split(".")[-1] for f in files if f != "restarts"]
    else:
        ens = [f"{f.split('.')[4]}.{f.split('.')[5]}" for f in files]

    return np.unique(ens)


def get_variable_files(
    ensemble_member: str,
    field: str,
    ssp: str = "BSSP370",
    historical: bool = True,
    frequency: str = "monthly",
    component: str = "lnd",
) -> list[str]:
    """Get full path list of all LENS2 files to read in given requested component,
    frequency, variable, ensemble member, and SSP scenario

    Args:
        ensemble_member (str): ensemble member
        field (str): variable field
        ssp (str, optional): SSP scenario. Defaults to 'BSSP370'.
        historical (bool, optional): whether to grab historical or future data. Defaults to True.
        frequency (str, optional): time frequency of output. Defaults to 'monthly'.
        component (str, optional): component name. Defaults to 'lnd'.
    Returns:
        list[str]: list of full path to files
    Raises:
        IOError: Could not find files for this set of inputs.
    """

    freq_cfg = get_tape(component, frequency)
    freq_tape = freq_cfg["tape"]
    freq_dir = freq_cfg["dir"]
    base_dir = get_top_dir(ssp)

    # determine field directory structure
    if ssp == "BSSP245" and not historical:
        # future BSSP245 is stored in a per-ensemble directory
        ensemble_dir = f"b.e21.BSSP245smbb.f09_g17.{ensemble_member}"
        top_dir = os.path.join(base_dir, ensemble_dir, component, "proc/tseries")
        field_dir = os.path.join(top_dir, freq_dir)
    elif ssp == "BSSP126":
        ensemble_dir = f"b.e21.BSSP126cmip6.f09_g17.CMIP6-SSP1-2.6.{ensemble_member}"
        top_dir = os.path.join(base_dir, ensemble_dir, component, "proc/tseries")
        field_dir = os.path.join(top_dir, freq_dir)
    elif ssp == "BHIST":
        ensemble_dir = f"b.e21.BHIST.f09_g17.CMIP6-historical.{ensemble_member}"
        top_dir = os.path.join(base_dir, ensemble_dir, component, "proc/tseries")
        field_dir = os.path.join(top_dir, freq_dir)
    else:
        # everything else has standard layout
        top_dir = os.path.join(base_dir, component, "proc/tseries")
        field_dir = os.path.join(top_dir, freq_dir, field)

    if ssp in ["BHIST", "BSSP126"]:
        pattern = f"b.e21.{ssp}*.{freq_tape}.{field}.*"
    else:
        # determine run type (historical vs future)
        run_type = "BHIST" if historical else ssp

        # build glob pattern
        pattern = f"b.e21.{run_type}*.f09_g17.{ensemble_member}*.{freq_tape}.{field}.*"

    # find files
    search_path = os.path.join(field_dir, pattern)
    files = sorted(glob.glob(search_path))

    if len(files) == 0:
        raise IOError(f"No files found for pattern {search_path}")

    return files


def get_file_dict(
    ensemble_member: str,
    field: str,
    ssp: str = "BSSP370",
    historical: bool = True,
    frequency: str = "monthly",
    component: str = "lnd",
) -> dict:
    """Returns a dictionary of file paths, one for each year in set of files

    Args:
        ensemble_member (str): ensemble member
        field (str): variable field
        ssp (str, optional): SSP scenario. Defaults to 'BSSP370'.
        historical (bool, optional): whether to grab historical or future data. Defaults to True.
        frequency (str, optional): _time frequency of output. Defaults to 'monthly'.
        component (str, optional): component name. Defaults to 'lnd'.

    Returns:
        dict: dictionary with year: [file paths]
    """

    # find all the relevant files for this set
    files = get_variable_files(
        ensemble_member, field, ssp, historical, frequency, component
    )
    file_paths = {}

    for file in files:
        # isolate years from the file name
        year_string = file.split(field)[-1]
        years_split = year_string.split("-")

        start_year = int(years_split[0][1:5])
        end_year = int(years_split[1][0:4])

        for year in np.arange(start_year, end_year + 1):
            file_paths[year] = file

    return file_paths


def get_lens2_files(
    ensembles: list[str],
    field: str,
    first_year: int,
    last_year: int,
    ssp: str = "BSSP370",
    frequency: str = "monthly",
    component: str = "lnd",
) -> tuple[list[list[str]], list[str]]:
    """Return file lists and valid ensembles for the given configuration.

    Args:
        ensemble_member (str): ensemble member
        field (str): variable field
        first_year (int): first year of data to grab
        last_year (int): last year of data to grab
        ssp (str, optional): SSP scenario. Defaults to 'BSSP370'.
        frequency (str, optional): time frequency of output. Defaults to 'monthly'.
        component (str, optional): component name. Defaults to 'lnd'.

    Returns:
        tuple[list[list[str]], list[str]]: list of files and list of valid ensembles
    """

    years = np.arange(first_year, last_year + 1)
    all_files = []
    valid_ensembles = []

    # loop through ensembles and pull in correct files
    for ensemble_member in ensure_list(ensembles):
        member_files = []
        last_file = None
        file_paths = {}

        for year in years:
            needs_new_dict = not file_paths or year == _YEAR_SSP_FIRST
            if needs_new_dict:

                # determine whether this year belongs to historical
                historical = year < _YEAR_SSP_FIRST

                # special rules around historical requests with non-370 SSPs
                if historical and ssp != "BSSP370" and ssp != "BSSP126":
                    mapped_ensemble = get_hist_member(ssp, ensemble_member)
                    scenario = "BSSP370"
                elif historical and ssp == "BSSP126":
                    mapped_ensemble = get_hist_member(ssp, ensemble_member)
                    scenario = "BHIST"
                else:
                    mapped_ensemble = ensemble_member
                    scenario = ssp
                file_paths = get_file_dict(
                    mapped_ensemble, field, scenario, historical, frequency, component
                )

            # pull file for this year if available
            path = file_paths.get(year)
            if path and path != last_file:
                member_files.append(path)
                last_file = path

        if member_files:
            all_files.append(member_files)
            valid_ensembles.append(ensemble_member)

    return all_files, valid_ensembles


def preprocess_lats(ds: xr.Dataset) -> xr.Dataset:
    """Preprocess a dataset by rounding latitudes and longitudes
    Needed for combining CAM runs across two different SSPs

    Args:
        ds (xr.Dataset): input xarray dataset

    Returns:
        xr.Dataset: output xarray dataset
    """
    ds = ds.assign_coords(
        {"lat": np.round(ds.lat.values, 6), "lon": np.round(ds.lon.values, 6)}
    )
    return ds


def ensure_list(x):
    """Ensures x is a list"""
    if isinstance(x, str):
        return [x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    return list(x) if isinstance(x, (list, tuple, set)) else [x]


def preprocess(
    ds: xr.Dataset, data_vars: list[str], preprocess_latitudes: bool = False
) -> xr.Dataset:
    """Preprocess CESM LENS data

    Args:
        ds (xr.Dataset): input dataset
        data_vars (list[str]): list of variables to read in
        preprocess_latitudes (bool, Optional): whether to pre-process the latitudes

    Returns:
        xr.Dataset: output pre-processed dataset
    """
    ds = ds[data_vars]
    if preprocess_latitudes:
        ds = preprocess_lats(ds)
    return ds


def get_lens2_data(
    ensembles: list[str],
    fields: list[str] | str,
    first_year: int,
    last_year: int,
    ssp: str = "BSSP370",
    frequency: str = "monthly",
    component: str = "lnd",
    time_chunk: int = 1000,
    preprocess_latitudes: bool = False,
) -> xr.Dataset:
    """Returns dataset of LENS2 data across all requested ensembles members and years,
    including the requested fields

    Args:
        ensembles (list[str]): list of ensemble strings to get
        fields (list[str] | str): list of variable fields to include
        first_year (int): first year in simulation to get
        last_year (int): last year in simulation to get
        ssp (str, optional): SSP scenario string. Defaults to 'BSSP370'
        frequency (str, optional): frequency of output. Defaults to 'monthly'.
        component (str, optional): component to get. Defaults to 'lnd'.
        time_chunk (int, optional): time chunks. Defaults to 1000.
        preprocess_latitudes (bool, optional): whether to preprocess latitudes. Defaults to False.

    Returns:
        xr.Dataset: output dataset
    """

    fields = ensure_list(fields)

    out_ds = xr.Dataset()
    reference_ensembles = None
    
    for field in fields:
        files, valid_ensembles = get_lens2_files(
            ensembles, field, first_year, last_year, ssp, frequency, component
        )
        if reference_ensembles is None:
            reference_ensembles = valid_ensembles 
        elif valid_ensembles != reference_ensembles:
            missing = set(reference_ensembles) - set(valid_ensembles)
            extra = set(valid_ensembles) - set(reference_ensembles)
            raise ValueError(
                f"Ensemble membership for field '{field}' does not match the first "
                f"field ('{fields[0]}'). "
                f"Missing: {sorted(missing)}; unexpected: {sorted(extra)}. "
                "Cannot concatenate fields with differing ensemble members."
            )
        data_sets = []
        for file_list in files:
            data_sets.append(
                xr.open_mfdataset(
                    file_list,
                    combine="nested",
                    data_vars="all",
                    concat_dim="time",
                    parallel=True,
                    chunks={"time": time_chunk},
                    engine="h5netcdf",
                    preprocess=functools.partial(
                        preprocess,
                        data_vars=[field],
                        preprocess_latitudes=preprocess_latitudes,
                    ),
                    decode_times=True,
                )
            )
        ds_field = xr.concat(data_sets, dim="ensemble")
        ds_field = ds_field.assign_coords(ensemble=valid_ensembles)

        out_ds[field] = ds_field[field]

    tmp_raw = xr.open_dataset(files[0][0])
    if preprocess_latitudes:
        tmp = preprocess_lats(tmp_raw)
    else:
        tmp = tmp_raw
    if component == "lnd":
        for variable in ["area", "landfrac", "landmask"]:
            out_ds[variable] = tmp[variable]

    if frequency == "monthly":
        t_start = f"{first_year}-01-01"
        out_ds["time"] = xr.cftime_range(
            start=t_start, periods=len(out_ds.time), freq="MS", calendar="noleap"
        )

    return out_ds.sortby("time").sel(time=slice(str(first_year), str(last_year)))


def get_target_grid(ds: xr.Dataset, var: str) -> xr.Dataset:
    """Creates a target grid from an input dataset for regridding

    Args:
        ds (xr.Dataset): input dataset
        var (str): variable to use

    Returns:
        xr.Dataset: output dataset with different land area metrics
    """
    target_grid = ds[var].isel(time=0).isel(ensemble=0)
    target_grid["area"] = ds["area"].fillna(0)
    target_grid["landmask"] = ds["landmask"].fillna(0)
    target_grid["landfrac"] = ds["landfrac"].fillna(0)
    target_grid["land_area"] = target_grid.area * target_grid.landfrac
    return target_grid


def regrid_elevation(elev: xr.DataArray, target_ds: xr.Dataset, var: str) -> xr.Dataset:
    """Regrids an input elevation based on a target input dataset

    Args:
        elev (xr.DataArray): elevation dataset
        target_ds (xr.Dataset): dataset to regrid to
        var (str): variable to base the regridding off of

    Returns:
        xr.Dataset: regridded elevation
    """
    target_grid = get_target_grid(target_ds, var)
    regridder = xe.Regridder(elev, target_grid, "conservative")
    elev_regrid = regridder(elev)
    elev_regrid["htopo"] = elev_regrid.landmask * elev_regrid.htopo

    return elev_regrid

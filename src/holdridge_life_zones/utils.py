"""Utility functions"""

import xarray as xr

def map_to_int(da: xr.DataArray, labels: list[str]) -> xr.DataArray:
    """Maps a string data array to an integer based on ordered input list

    Args:
        da (xr.DataArray): input string data array
        labels (list[str]): ordered list

    Returns:
        xr.DataArray: output integer array
    """
    
    mapping_dict = {label: i for i, label in enumerate(labels)}
    zones = xr.apply_ufunc(
        lambda z: mapping_dict.get(z, -1),  # returns -1 if z not found (e.g., nan)
        da,
        vectorize=True,
        dask="allowed",  # optional, if you're using dask
        output_dtypes=[int]
    )
    
    return zones


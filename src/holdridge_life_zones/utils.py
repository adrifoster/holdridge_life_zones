"""Utility functions"""

from pathlib import Path
import os

import xarray as xr
import pandas as pd
import numpy as np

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
        output_dtypes=[int],
    )

    return zones

def load_zone_style(data_dir: str | Path, type='aggregated') -> dict:
    """Load consolidated-zone colors and labels for figures.
    
    Args:
        data_dir (str): path to holdridge_zones.csv file 
    
    Returns:
        dict: dict with keys: 'zones', 'colors', 'color_dict', 'label_dict'

    """
    df = pd.read_csv(os.path.join(data_dir, "holdridge_zones.csv"))
    if type == 'aggregated':
        aggregated = (
            df[["aggregated_zone", "aggregated_zone_index", "aggregated_color"]]
            .drop_duplicates()
            .sort_values("aggregated_zone_index")
        )
        zones = aggregated["aggregated_zone"].to_numpy()
        colors = aggregated["aggregated_color"].to_numpy()
        idx = np.arange(len(colors))
    else:
        full = (
            df[["holdridge_zone", "holdridge_zone_index", "color"]]
            .drop_duplicates()
            .sort_values("holdridge_zone_index")
        )
        zones = full["holdridge_zone"].to_numpy()
        colors = full["color"].to_numpy()
        idx = np.arange(len(colors))

    return {
        "zones": zones,
        "colors": colors,
        "color_dict": dict(zip(idx, colors)),
        "label_dict": dict(zip(idx, zones)),
    }

    
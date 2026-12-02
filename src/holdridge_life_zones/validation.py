"""Helper functions for validating Holdridge Biomes against Dinerstein Ecoregions"""

import yaml
import numpy as np
import pandas as pd
import xarray as xr

def load_dinerstein_mapping(cfg_file):
    with open(cfg_file) as f:
        cfg = yaml.safe_load(f)
    return {k: set(v) for k, v in cfg["hlz_to_dinerstein"].items()}


def calculate_agreement_map(hlz_da: xr.DataArray, ecoregions: xr.DataArray,
                            mapping_dict: dict[int, set[int]],
                            mask_regions: list[int] = [9, 10, 14]) -> tuple[xr.DataArray, xr.DataArray]:
    """Calculate agreement between an input holdridge life zone array and a dinerstein
    biome array

    Args:
        hlz_da (xr.DataArray): Holdridge Life Zones
        ecoregions (xr.DataArray): Dinerstein Ecoregions
        mapping_dict (dict[int, set[int]]): mapping dict between HLZ ints and sets of Dinerstein ints
        mask_regions (list[int], optional): Dinerstein ecoregions to mask. Defaults to [9, 10, 14].
        mask_zone (int, optional): HLZ life zones to mask. Defaults to 2.

    Returns:
        tuple[xr.DataArray, xr.DataArray]: agreement array, valid (non-masked) array
    """
    
    agree = xr.zeros_like(hlz_da, dtype=bool)
    for zone_code, biome_set in mapping_dict.items():
        agree |= (hlz_da == zone_code) & ecoregions.isin(list(biome_set))
    
    valid = (
        hlz_da.notnull() & ecoregions.notnull()
        & ~ecoregions.isin(mask_regions)               
        & (hlz_da.lat > -60)
    )

    return agree, valid


def calculate_total_agreement(hlz_da: xr.DataArray, agree: xr.DataArray, valid: xr.DataArray,
                        land_area: xr.DataArray | None=None):
    """Calculate proportion of land area of agreement

    Args:
        hlz_da (xr.DataArray): HLZ data array
        agree (xr.DataArray): agreement array
        valid (xr.DataArray): valid (non-masked) array
        land_area (xr.DataArray | None, optional): Land area. Defaults to None.

    Returns:
        float: proportion of land area agreement between HLZ and Dinerstein
    """
    if land_area is None:
        w = np.cos(np.deg2rad(hlz_da.lat)).broadcast_like(agree).where(valid)
    else:
        w = land_area.broadcast_like(agree).where(valid)
        
    return (agree * w).sum(dim=['lat', 'lon']) / w.sum(dim=['lat', 'lon'])


def calculate_agreement_df(hlz_da: xr.DataArray, ecoregions: xr.DataArray,
                       valid: xr.DataArray, agree: xr.DataArray,
                       land_area: xr.DataArray | None = None) -> pd.DataFrame:
    """Calculate agreement dataframe

    Args:
        hlz_da (xr.DataArray): Holdridge Life Zones
        ecoregions (xr.DataArray): Dinerstein ecoregions
        valid (xr.DataArray): Valid (non-masked) data array
        agree (xr.DataArray): Agreement data array
        land_area (xr.DataArray | None, optional): Land area. Defaults to None.

    Returns:
        pd.DataFrame: _description_
    """
    
    if land_area is None:
        w = np.cos(np.deg2rad(hlz_da.lat)).broadcast_like(hlz_da)
    else:
        w = land_area.broadcast_like(hlz_da)
    
    df = (
        xr.Dataset({
            "zone": hlz_da,
            "biome": ecoregions,
            "area": w,
            "valid": valid,
            "agree": agree
            })
        .to_dataframe().reset_index())
    
    df = df[df["valid"]]

    return df


def calculate_agree_metrics(df: pd.DataFrame):

    pz = df.assign(aw=df.agree*df.area).groupby("zone").agg(num=("aw", "sum"), den=("area","sum"))
    pz["agreement"] = pz.num / pz.den

    pb = df.assign(aw=df.agree*df.area).groupby("biome").agg(num=("aw","sum"), den=("area","sum"))
    pb["agreement"] = pb.num / pb.den
    
    mism = df[~df["agree"]]
    mismatch = mism.groupby("biome")["area"].sum() / mism["area"].sum()
    
    confusion = mism.groupby(["zone","biome"])["area"].sum().unstack(fill_value=0)
    confusion = confusion.div(confusion.sum(axis=1), axis=0)   # row-normalize
    
    return pz, pb, mismatch, confusion


def _weights(hlz_da, agree, valid, land_area=None):
    base = np.cos(np.deg2rad(hlz_da.lat)) if land_area is None else land_area
    w = base.broadcast_like(agree).where(valid)
    return w / w.sum()          # NaN outside valid; sums to 1 over valid cells


def calculate_kappa(hlz_da, biome_grid, biom_map, agree, valid, land_area=None):
    w = _weights(hlz_da, agree, valid, land_area)

    p_o = float((agree * w).sum())

    p_e = 0.0
    for zone_code, biome_set in biom_map.items():
        p_h = float(((hlz_da == zone_code) * w).sum())
        p_d = float((biome_grid.isin(list(biome_set)) * w).sum())
        p_e += p_h * p_d

    return (p_o - p_e) / (1 - p_e), p_o, p_e
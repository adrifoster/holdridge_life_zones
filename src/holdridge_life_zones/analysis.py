"""Functions for analysis of Holdridge Life Zones data"""

import xarray as xr

ANTARCTICA_LAT = -60.0

def get_perc_land_change(da, land_area, landfrac, y1, y2):

    da1 = da.sel(year=y1)
    da2 = da.sel(year=y2)

    land_weight = land_area.where(landfrac > 0)
    
    # exclude Antarctica
    land_weight = land_weight.where(land_weight.lat > -60.0)
    
    total_area = land_weight.sum()

    changed = da1 != da2
    dat = changed*land_weight
    prop_dat = dat.sum(dim=['lat', 'lon'])/total_area

    return prop_dat

def get_perc_land_area(da, zone, land_area, landfrac, year, type='equals'):

    da_sub = da.sel(year=year)

    land_weight = land_area.where(landfrac > 0)
    land_weight = land_weight.where(land_weight.lat > -60.0)
    total_area = land_weight.sum()

    if type == 'equals':
        zone_mask = da_sub == zone
    elif type == 'gt':
        zone_mask = da_sub > zone
    elif type == 'lt':
        zone_mask = da_sub < zone
        
    dat = zone_mask*land_weight
    prop_dat = dat.sum(dim=['lat', 'lon'])/total_area

    return prop_dat


def print_prop_land_area_diff(ds, variable, y1, y2):
    
    # total percent of land change
    prop_y1_y2 = get_perc_land_change(ds[variable],
                                     ds.land_area,
                                     ds.landfrac,
                                     y1, y2)
    
    print(f"Proportion changed from {y1} - {y2}:")
    print(f"Mean: {(prop_y1_y2.mean(dim='ensemble').values)*100.0:.0f}%")
    

def print_gross_change_props(df, zone_name, year):
    df_sub = df[df.zone_name == zone_name].copy()
    df_year = df_sub[df_sub.year == year].copy()
        
    print(f"Proportion gained from 2000 - {year}:")
    print(f"Mean: {(df_year.prop_gain_mean.values[0]):.0f}%")
    
    print(" ")
    print(f"Proportion lost from 2000 - {year}:")
    print(f"Mean: {(df_year.prop_loss_mean.values[0]):.0f}%")
    

def print_prop_land_area(ds, variable, zone, year, type='equals'):
    
    # total percent of land change
    prop_year = get_perc_land_area(ds[variable], zone,
                                     ds.land_area,
                                     ds.landfrac,
                                     year, type=type)

    print(f"Proportion by {year}:")
    print(f"Mean: {(prop_year.mean(dim='ensemble').values)*100.0:.0f}%")
    

def print_change_props(df, zone_name, year):
    df_sub = df[df.zone_name == zone_name].copy()
    df_year = df_sub[df_sub.period == year]
    
    print(f"Proportion changed from 2000 - {year}:")
    print(f"Mean: {(df_year.prop_change.mean()):.0f}%")
    
    
def slope_to_pct(trend):
    """Convert a log2-space linear trend to percent change: (2^slope - 1)·100."""
    return (2**trend - 1) * 100

def get_total_avoidable(da_a, da_b, y1, y2, area, landfrac):

    valid = (landfrac > 0.0) & (landfrac.lat > ANTARCTICA_LAT)
    
    da_a_y1 = da_a.sel(year=y1)
    da_a_y2 = da_a.sel(year=y2)
    
    da_b_y1 = da_b.sel(year=y1)
    da_b_y2 = da_b.sel(year=y2)
    
    shifted_a = (da_a_y1 != da_a_y2) & valid
    shifted_b = (da_b_y1 != da_b_y2) & valid

    only_a = (shifted_a) & (~shifted_b) & (valid)

    dims = ["lat", "lon"]

    tot_a = (shifted_a * area).sum(dim=dims).values
    tot_b = (shifted_b * area).sum(dim=dims).values
    tot_only = (only_a * area).sum(dim=dims).values
    tot_land = (valid * area).sum(dims).values
    return {
        "pct_of_a_shifts_not_in_b": 100 * tot_only / tot_a,
        "pct_of_land":              100 * tot_only / tot_land,
        "pct_of_b_shifts":          100 * tot_only / tot_b,
        "pct_a": 100 * tot_a / tot_land,
        "pct_b": 100 * tot_b / tot_land,
    }
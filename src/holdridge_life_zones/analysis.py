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


def print_prop_land_area_diff(ds, variable, y0=2000, y1=2050, y2=2095):
    
    # total percent of land change
    prop_2000_2050 = get_perc_land_change(ds[variable],
                                     ds.land_area,
                                     ds.landfrac,
                                     y0, y1)
    
    prop_2000_2095 = get_perc_land_change(ds[variable],
                                     ds.land_area,
                                     ds.landfrac,
                                     y0, y2)
        
    print(f"Proportion changed from {y0} - {y1}:")
    print(f"5th: {(prop_2000_2050.quantile(0.05, dim='ensemble').values)*100.0:.0f}%")
    print(f"25th: {(prop_2000_2050.quantile(0.25, dim='ensemble').values)*100.0:.0f}%")
    print(f"Mean: {(prop_2000_2050.mean(dim='ensemble').values)*100.0:.0f}%")
    print(f"SD: {(prop_2000_2050.std(dim='ensemble').values)*100.0:.0f}%")
    print(f"75th: {(prop_2000_2050.quantile(0.75, dim='ensemble').values)*100.0:.0f}%")
    print(f"95th: {(prop_2000_2050.quantile(0.95, dim='ensemble').values)*100.0:.0f}%")
    
    print(" ")
    print(f"Proportion changed from {y0} - {y2}:")
    print(f"5th: {(prop_2000_2095.quantile(0.05, dim='ensemble').values)*100.0:.0f}%")
    print(f"25th: {(prop_2000_2095.quantile(0.25, dim='ensemble').values)*100.0:.0f}%")
    print(f"Mean: {(prop_2000_2095.mean(dim='ensemble').values)*100.0:.0f}%")
    print(f"SD: {(prop_2000_2095.std(dim='ensemble').values)*100.0:.0f}%")
    print(f"75th: {(prop_2000_2095.quantile(0.75, dim='ensemble').values)*100.0:.0f}%")
    print(f"95th: {(prop_2000_2095.quantile(0.95, dim='ensemble').values)*100.0:.0f}%")


def print_gross_change_props(df, zone_name, y1=2050, y2=2095):
    df_sub = df[df.zone_name == zone_name].copy()
    df_y1 = df_sub[df_sub.year == y1].copy()
    df_y2 = df_sub[df_sub.year == y2].copy()
        
    print(f"Proportion gained from 2000 - 2050:")
    print(f"5th: {(df_y1.prop_gain_p05.values[0]):.0f}%")
    print(f"Mean: {(df_y1.prop_gain_mean.values[0]):.0f}%")
    print(f"95th: {(df_y1.prop_gain_p95.values[0]):.0f}%")
    
    print(" ")
    print(f"Proportion lost from 2000 - 2050:")
    print(f"5th: {(df_y1.prop_loss_p05.values[0]):.0f}%")
    print(f"Mean: {(df_y1.prop_loss_mean.values[0]):.0f}%")
    print(f"95th: {(df_y1.prop_loss_p95.values[0]):.0f}%")
    
    print("------------------------------------------------")
    
    print(f"Proportion gained from 2000 - 2095:")
    print(f"5th: {(df_y2.prop_gain_p05.values[0]):.0f}%")
    print(f"Mean: {(df_y2.prop_gain_mean.values[0]):.0f}%")
    print(f"95th: {(df_y2.prop_gain_p95.values[0]):.0f}%")
    
    print(" ")
    print(f"Proportion lost from 2000 - 2095:")
    print(f"5th: {(df_y2.prop_loss_p05.values[0]):.0f}%")
    print(f"Mean: {(df_y2.prop_loss_mean.values[0]):.0f}%")
    print(f"95th: {(df_y2.prop_loss_p95.values[0]):.0f}%")


def print_prop_land_area(ds, variable, zone, y1=2050, y2=2095, type='equals'):
    
    # total percent of land change
    prop_2050 = get_perc_land_area(ds[variable], zone,
                                     ds.land_area,
                                     ds.landfrac,
                                     y1, type=type)
    
    prop_2100 = get_perc_land_area(ds[variable], zone,
                                     ds.land_area,
                                     ds.landfrac,
                                     y2, type=type)

    print(f"Proportion by {y1}:")
    print(f"5th: {(prop_2050.quantile(0.5, dim='ensemble').values)*100.0:.0f}%")
    print(f"Mean: {(prop_2050.mean(dim='ensemble').values)*100.0:.0f}%")
    print(f"95th: {(prop_2050.quantile(0.95, dim='ensemble').values)*100.0:.0f}%")
    print(f"SD: {(prop_2050.std(dim='ensemble').values)*100.0:.0f}%")
    
    print(" ")
    print(f"Proportion by {y2}:")
    print(f"5th: {(prop_2100.quantile(0.5, dim='ensemble').values)*100.0:.0f}%")
    print(f"Mean: {(prop_2100.mean(dim='ensemble').values)*100.0:.0f}%")
    print(f"95th: {(prop_2100.quantile(0.95, dim='ensemble').values)*100.0:.0f}%")
    print(f"SD: {(prop_2100.std(dim='ensemble').values)*100.0:.0f}%")


def print_change_props(df, zone_name):
    df_sub = df[df.zone_name == zone_name].copy()
    df_2050 = df_sub[df_sub.period == 2050]
    df_2095 = df_sub[df_sub.period == 2095]
    sd_2050 = df_2050.prop_change.std()
    sd_2095 = df_2095.prop_change.std()
    
    print(f"Proportion changed from 2000 - 2050:")
    print(f"5th: {(df_2050.prop_change.quantile(0.05)):.0f}%")
    print(f"Mean: {(df_2050.prop_change.mean()):.0f}%")
    print(f"95th: {(df_2050.prop_change.quantile(0.95)):.0f}%")
    print(f"SD: {(sd_2050):.0f}%")
    
    print(" ")
    print(f"Proportion changed from 2050 - 2100:")
    print(f"5th: {(df_2095.prop_change.quantile(0.05)):.0f}%")
    print(f"Mean: {(df_2095.prop_change.mean()):.0f}%")
    print(f"95th: {(df_2095.prop_change.quantile(0.95)):.0f}%")
    print(f"SD: {(sd_2095):.0f}%")
    
def slope_to_pct(trend):
    """Convert a log2-space linear trend to percent change: (2^slope - 1)·100."""
    return (2**trend - 1) * 100

def get_total_avoidable(da_high, da_low, y1, y2, area, landfrac):
    da_high_y1 = da_high.sel(year=y1)
    da_high_y2 = da_high.sel(year=y2)
    shifted_high = da_high_y1 != da_high_y2

    da_low_y1 = da_low.sel(year=y1)
    da_low_y2 = da_low.sel(year=y2)
    shifted_low = da_low_y1 != da_low_y2

    avoidable = shifted_high & ~shifted_low & (landfrac > 0.0) & (landfrac.lat > ANTARCTICA_LAT)

    area_high = (shifted_high * area).sum(dim=["lat", "lon"]).values
    area_avoided = (avoidable * area).sum(dim=["lat", "lon"]).values
    return area_avoided / area_high * 100
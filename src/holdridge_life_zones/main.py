"""Main functions for doing analyses"""

import dask
import xarry as xr

import holdridge_life_zones.climate as clim
import holdridge_life_zones.lens2 as lens


def process_lens_ensemble(ensemble: str, first_year: int, last_year: int,
                          hrly_lnd_fields: list[str], monthly_lnd_fields: list[str],
                          elev: xr.Dataset) -> xr.Dataset:
    
    # hourly
    with dask.config.set(**{'array.slicing.split_large_chunks': True}):
        ds_hourly = lens.get_lens2_data([ensemble], hrly_lnd_fields,
                                        first_year, last_year, frequency='hourly')
    
    # monthly
    with dask.config.set(**{'array.slicing.split_large_chunks': True}):
        ds = lens.get_lens2_data([ensemble], monthly_lnd_fields,
                                 first_year, last_year)

    # regrid elevation
    elev_regrid = lens.regrid_elevation(elev, ds, monthly_lnd_fields[0])

    # calculate annual variables
    print("Calculating annual variables...")
    clim_dat_370 = clim.get_holdridge_climate(ds, ds_hourly, elev_regrid.htopo)
    
    # compute
    # use the synchronous scheduler for the entire block to prevent NetCDF thread
    # collisions
    print("Loading data...")
    with dask.config.set(scheduler="synchronous"):
        out_dat = clim_dat_370.compute()

    # set ensemble string
    out_dat['ensemble'] = [ensemble]
    
    ds.close()
    ds_hourly.close()
    
    return out_dat


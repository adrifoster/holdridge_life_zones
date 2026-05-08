"""Main functions for doing analyses"""

import dask
import xarray as xr

import holdridge_life_zones.climate as clim
import holdridge_life_zones.lens2 as lens


def process_ensemble(ensemble, first_year, last_year, hrly_lnd_fields,
                     monthly_lnd_fields, ssp='BSSP370'):
    
    # # hourly
    # with dask.config.set(**{'array.slicing.split_large_chunks': True}):
    #    ds_hourly = lens.get_lens2_data([ensemble], hrly_lnd_fields,
    #                                    first_year, last_year, frequency='hourly')
    
    # monthly
    with dask.config.set(**{'array.slicing.split_large_chunks': True}):
        ds = lens.get_lens2_data([ensemble], monthly_lnd_fields,
                                 first_year, last_year, ssp=ssp)

    # calculate annual variables
    print("Calculating annual variables...")
    clim_dat = clim.get_holdridge_climate(ds)
    
    # compute
    # use the synchronous scheduler for the entire block to prevent NetCDF thread
    # collisions
    print("Loading data...")
    with dask.config.set(scheduler="synchronous"):
        out_dat = clim_dat.compute()

    # set ensemble string
    out_dat['ensemble'] = [ensemble]
    
    ds.close()
    # ds_hourly.close()
    
    return out_dat

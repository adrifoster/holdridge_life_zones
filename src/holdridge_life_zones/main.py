"""Main functions for doing analyses"""

import dask
import xarray as xr

import holdridge_life_zones.climate as clim
import holdridge_life_zones.lens2 as lens


def process_ensemble(ensemble, first_year, last_year, frost_fields, frost_freq,
                     frost_comp,  monthly_lnd_fields, ssp='BSSP370',
                     preprocess_lats=False):
    
    # frost data
    with dask.config.set(**{'array.slicing.split_large_chunks': True}):
       ds_frost = lens.get_lens2_data([ensemble], frost_fields,
                                       first_year, last_year, frequency=frost_freq,
                                       component=frost_comp, ssp=ssp,
                                       preprocess_latitudes=preprocess_lats)
    
    # monthly
    with dask.config.set(**{'array.slicing.split_large_chunks': True}):
        ds = lens.get_lens2_data([ensemble], monthly_lnd_fields,
                                 first_year, last_year, ssp=ssp,
                                 preprocess_latitudes=preprocess_lats)
        

    # coordinates are slightly off
    ds_frost.coords['lat'] = ds.lat.values
    ds_frost.coords['lon'] = ds.lon.values
    
    # calculate annual variables
    print("Calculating annual variables...")
    clim_dat = clim.get_holdridge_climate(ds, ds_frost, frost_temp_var=frost_fields[0],
                                          frost_frequency=frost_freq)
    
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

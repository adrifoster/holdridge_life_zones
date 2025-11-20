import os
import glob
import xarray as xr
import numpy as np
import xesmf as xe

_FREQUENCY_DICT = {
    'lnd': {
        'monthly': {
            'dir': 'month_1',
            'tape': 'h0'
    },
        'daily': {
            'dir': 'day_1',
            'tape': 'h5',
    },
        'hourly': {
            'dir': 'hour_3',
            'tape': 'h7',
        },
        'yearly': {
            'dir': 'day_365',
            'tape': 'h3',
        },
    },
    'atm': {
        'monthly': {
            'dir': 'month_1',
            'tape': 'h0'
    },
        'daily': {
            'dir': 'day_1',
            'tape': 'h5'
    }
    }
    
}

def get_target_grid(ds, var):
    
    target_grid = ds[var].isel(time=0).isel(ensemble=0)
    target_grid["area"] = ds["area"].fillna(0)
    target_grid["landmask"] = ds["landmask"].fillna(0)
    target_grid["landfrac"] = ds["landfrac"].fillna(0)
    target_grid["land_area"] = target_grid.area * target_grid.landfrac
    return target_grid

def get_all_CESM2_members() -> list[str]:
    """Get a list of all CESM2 LENS enemble members

    Returns:
        list[str]: list of all CESM2 LENS ensemble members
    """
    members = []
    
    for i, j in zip(1001 + 20*np.arange(10), 1 + np.arange(10)):
        member = f"LE2-{i}.{str(j).zfill(3)}"
        members.append(member)
    for i in [1231, 1251, 1281, 1301]:
        for j in 1 + np.arange(10):
            member = f"LE2-{i}.{str(j).zfill(3)}"
            members.append(member)
            
    return members

def get_all_members(model: str) -> list[str]:
    """Get a list of all LENS enemble members depending on model

    Args:
        model (str): model name ['CESM1' or 'CESM2']

    Raises:
        ValueError: input model name not CESM1 or CESM2

    Returns:
        list[str]: list of all ensemble members for model
    """
    if model == 'CESM2':
        return get_all_CESM2_members()
    raise ValueError('model must be "CESM2"')

def get_cesm2_files(component: str, frequency: str, field: str, ensemble_member: str, historical: bool=True):
    
    top_dir = os.path.join('/glade/campaign/cgd/cesm/CESM2-LE/timeseries',
                           component, 'proc/tseries')
    
    field_dir = os.path.join(top_dir, _FREQUENCY_DICT[component][frequency]['dir'], field)
    tape = _FREQUENCY_DICT[component][frequency]['tape']
    
    if historical:
        run_type = 'BHIST'
    else:
        run_type = 'BSSP370'
        
    files = glob.glob(os.path.join(field_dir, f"b.e21.{run_type}cmip6.f09_g17.{ensemble_member}*.{tape}.{field}*"))
    
    return sorted(files)

def get_file_dict(model: str, ensemble_member: str, field: str, historical: bool=True, 
              frequency: str='monthly', component: str='lnd'):
    
    #ensemble_string = get_all_members(model)[ensemble_member]

    # find all the relevant files
    if model == 'CESM2':
        files = get_cesm2_files(component, frequency, field, ensemble_member, historical)
        if len(files) == 0:
            raise RuntimeError("Could not find any files.")
    else:
        raise ValueError('Must choose model "CESM2"')

    # append the file path to the correct year
    file_paths = {}
    for file in files:
        # isolate years from the file name
        year_string = file.split(field)[-1]
        years_split = year_string.split('-')
        
        start_year = int(years_split[0][1:5])
        end_year = int(years_split[1][0:4])

        for year in np.arange(start_year, end_year + 1):
            file_paths[year] = file
            
    return file_paths

def is_first_non_historical(model, year):
    if model == 'CESM1' and year == 2006:
        return True
    if model == 'CESM2' and year == 2015:
        return True
        
    return False

def is_historical(model, year):
    if model == 'CESM1' and year > 2005:
        return False
    if model == 'CESM2' and year > 2014:
        return False
        
    return True

def get_lens_files(model: str, ensembles: list[str], field: str, first_year: int,
              last_year: int, frequency: str='monthly', component: str='lnd'):
    
    years = np.arange(first_year, last_year + 1)
    all_files = []
    valid_ensembles = []

    for ensemble in ensembles:        
        ensemble_files = []
        last_file = None
        file_paths = {}

        for year in years:
            # update filepaths if needed
            if not file_paths or is_first_non_historical(model, year):
                hist = is_historical(model, year)
                file_paths = get_file_dict(model, ensemble, field, hist,
                                                         frequency, component)

            # add file if it exists and is new
            if year in file_paths:
                file = file_paths[year]
                if file != last_file:
                    ensemble_files.append(file)
                    last_file = file

        if ensemble_files:
            all_files.append(ensemble_files)
            valid_ensembles.append(ensemble)

    return all_files, valid_ensembles

def get_biomass_burning_ensembles():

    dir = '/glade/campaign/cgd/cesm/CESM2-LE/timeseries/lnd/proc/tseries/month_1/TSA'
    files = sorted(os.listdir(dir))
    files = np.array(files)
    
    type = [f.split('.')[2] for f in files]
    bhist_cmip6 = np.where(np.array(type) == 'BHISTcmip6')[0]
    bssp370_cmip6 = np.where(np.array(type) == 'BSSP370cmip6')[0]
    
    bhist_cmip6_files = [files[i] for i in bhist_cmip6]
    bssp370_cmip6_files = [files[i] for i in bssp370_cmip6]
    
    bhist_cmip6_ens = [f"{f.split('.')[4]}.{f.split('.')[5]}" for f in bhist_cmip6_files]
    bssp370_cmip6_ens = [f"{f.split('.')[4]}.{f.split('.')[5]}" for f in bssp370_cmip6_files]
    
    both = bhist_cmip6_ens + bssp370_cmip6_ens
    return np.unique(both)

def all_equal_files(files):
    num_files = np.array([len(ensemble_files) for ensemble_files in files])
    return np.sum(num_files == num_files[0]) == len(num_files)

def get_lens_data(model: str, ensembles: list[str], fields: list[str], 
             first_year: int, last_year: int, frequency: str='monthly',
             component: str='lnd', chunks={'time': 1000}):

    # instantiate Dataset
    ds = xr.Dataset()    
    
    # allow for single field or list of fields
    if type(fields) == str: 
        fields = [fields]  
    
    # add fields one at a time to the dataset
    for field in fields:
        files, valid_ensembles = get_lens_files(model, ensembles, field, first_year, last_year, 
                               frequency, component)
        ensemble_da = xr.DataArray(valid_ensembles, dims='ensemble', name='ensemble')
        dims = [ensemble_da, 'time']

        if all_equal_files(files): 
            # read all data in one go
            ds_field = xr.open_mfdataset(files, combine='nested', 
                                   parallel=True, concat_dim=dims, chunks=chunks)
        else:      
            # read data one member at a time and then concat
            data_sets = []
            for file_list in files:
                data_sets.append(xr.open_mfdataset(file_list, combine='nested', 
                                                   parallel=True, concat_dim=['time'], 
                                                   chunks=chunks))
            ds_field = xr.concat(data_sets, dim=ensemble_da)
        ds[field] = ds_field[field]

    # grab one copy of the various extra variables, e.g. landfrac, area
    tmp = xr.open_dataset(files[0][0])
    for variable in tmp.data_vars:
        if 'time' not in tmp[variable].coords:
            ds[variable] = tmp[variable]

    # quick fix to adjust time vector for monthly data        
    if frequency == 'monthly':
        num_months = len(ds.time)
        yr0 = ds['time.year'][0].values
        ds['time'] = xr.cftime_range(str(yr0), periods=num_months, freq='MS')

    return ds.sel(time=slice(str(first_year), str(last_year)))

def regrid_elevation(elev, target_ds, var):
    target_grid = get_target_grid(target_ds, var)
    regridder = xe.Regridder(elev, target_grid, 'conservative')
    elev_regrid = regridder(elev)
    elev_regrid['data'] = elev_regrid.landmask*elev_regrid.data
    
    return elev_regrid
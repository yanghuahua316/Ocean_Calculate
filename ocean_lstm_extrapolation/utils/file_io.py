#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
File I/O utilities for NetCDF files
"""

import numpy as np
import xarray as xr


def save_extrapolated_nc(output_path, depths, data, data_type, nodata_value, target_depth=10000):
    """
    Save extrapolated data to NetCDF file

    Args:
        output_path: Output file path
        depths: Depth array
        data: Data array (depth, lat, lon)
        data_type: 'temperature' or 'salinity'
        nodata_value: Invalid data value
        target_depth: Target extrapolation depth
    """
    print(f"\nSaving {data_type} extrapolated data to {output_path}...")

    # Create coordinates
    num_depths, num_lats, num_lons = data.shape

    coords = {
        'depth': ('depth', depths),
        'lat': ('lat', np.arange(num_lats)),
        'lon': ('lon', np.arange(num_lons))
    }

    # Create data variable
    if data_type == 'temperature':
        var_name = 'temperature'
        data_vars = {
            var_name: (('depth', 'lat', 'lon'), data)
        }
    else:
        var_name = 'salinity'
        data_vars = {
            var_name: (('depth', 'lat', 'lon'), data)
        }

    # Create dataset
    dataset = xr.Dataset(data_vars=data_vars, coords=coords)

    # Add global attributes
    dataset.attrs['title'] = f'LSTM Extrapolated Ocean {data_type.title()} Data'
    dataset.attrs['description'] = f'LSTM extrapolated {data_type} data to {target_depth}m depth'
    dataset.attrs['extrapolation_method'] = 'PyTorch LSTM Neural Network'
    dataset.attrs['target_depth'] = target_depth
    dataset.attrs['institution'] = 'Ocean Data Analysis System'
    dataset.attrs['source'] = 'LSTM Neural Network Extrapolation'
    dataset.attrs['references'] = 'Deep Learning for Ocean Data Extrapolation'
    dataset.attrs['Conventions'] = 'CF-1.8'
    dataset.attrs['coordinate_system'] = 'GCS_WGS_1984'
    dataset.attrs['geospatial_vertical_units'] = 'meters'
    dataset.attrs['geospatial_vertical_positive'] = 'down'

    # Add coordinate attributes
    dataset['depth'].attrs['standard_name'] = 'depth'
    dataset['depth'].attrs['long_name'] = 'depth below sea surface'
    dataset['depth'].attrs['units'] = 'm'
    dataset['depth'].attrs['axis'] = 'Z'
    dataset['depth'].attrs['positive'] = 'down'

    dataset['lat'].attrs['standard_name'] = 'latitude'
    dataset['lat'].attrs['long_name'] = 'latitude'
    dataset['lat'].attrs['units'] = 'degrees_north'
    dataset['lat'].attrs['axis'] = 'Y'

    dataset['lon'].attrs['standard_name'] = 'longitude'
    dataset['lon'].attrs['long_name'] = 'longitude'
    dataset['lon'].attrs['units'] = 'degrees_east'
    dataset['lon'].attrs['axis'] = 'X'

    # Add variable attributes
    if data_type == 'temperature':
        dataset[var_name].attrs['standard_name'] = 'sea_water_temperature'
        dataset[var_name].attrs['long_name'] = 'Sea Water Temperature'
        dataset[var_name].attrs['units'] = 'degrees_C'
    else:
        dataset[var_name].attrs['standard_name'] = 'sea_water_salinity'
        dataset[var_name].attrs['long_name'] = 'Sea Water Salinity'
        dataset[var_name].attrs['units'] = 'PSU'

    dataset[var_name].attrs['extrapolation_method'] = 'LSTM Neural Network'
    dataset[var_name].attrs['extrapolation_target_depth'] = f'{target_depth}m'
    dataset[var_name].attrs['_FillValue'] = nodata_value

    # Save to file
    dataset.to_netcdf(output_path, format='NETCDF4')
    print(f"Successfully saved: {output_path}")
    print(f"  Shape: {data.shape}")
    print(f"  Depth range: {depths.min():.1f} - {depths.max():.1f}m")

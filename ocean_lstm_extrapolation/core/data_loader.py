#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Data loading and variable identification utilities
"""

import numpy as np
import xarray as xr
import netCDF4 as nc


class DataLoader:
    """Load and identify variables in NetCDF files"""

    @staticmethod
    def load_nc_files_optimized(file_paths):
        """
        Load NC files

        Args:
            file_paths: Dictionary of file paths

        Returns:
            datasets: Dictionary of xarray datasets
        """
        print("Loading NC files...")
        datasets = {}

        for key, path in file_paths.items():
            try:
                print(f"Loading {key}: {path}")

                try:
                    nc_file = nc.Dataset(path, 'r')

                    variables = {}
                    coords = {}

                    for var_name in nc_file.variables:
                        var = nc_file.variables[var_name]
                        var_data = var[:]

                        if len(var.dimensions) == 1 and var_name in var.dimensions:
                            coords[var_name] = (var_name, var_data)
                        else:
                            variables[var_name] = (var.dimensions, var_data)

                    ds = xr.Dataset(variables, coords=coords)
                    nc_file.close()

                except Exception as e1:
                    print(f"  netCDF4 method failed: {e1}")
                    try:
                        ds = xr.open_dataset(path, engine='netcdf4')
                    except Exception as e2:
                        print(f"  All methods failed: {e2}")
                        continue

                datasets[key] = ds
                print(f"  Successfully loaded, dimensions: {dict(ds.dims)}")

            except Exception as e:
                print(f"Error loading {key}: {e}")
                continue

        return datasets

    @staticmethod
    def identify_variables_enhanced(dataset):
        """
        Enhanced variable identification

        Args:
            dataset: xarray Dataset

        Returns:
            vars_dict: Dictionary mapping variable types to names
        """
        vars_dict = {}
        var_names = list(dataset.variables.keys())

        print(f"All variables in dataset: {var_names}")

        # Identify depth variable
        depth_candidates = ['depth', 'lev', 'level', 'z', 'deptht', 'olevel', 'depth_std', 'Z']
        for candidate in depth_candidates:
            matches = [v for v in var_names if candidate.lower() in v.lower()]
            if matches:
                vars_dict['depth'] = matches[0]
                print(f"  Identified depth variable: {matches[0]}")
                break

        # Identify temperature variable
        temp_candidates = ['temp', 'temperature', 'thetao', 'votemper', 'to', 'sea_temp', 'TEMP']
        for candidate in temp_candidates:
            matches = [v for v in var_names if candidate.lower() in v.lower()]
            if matches:
                vars_dict['temperature'] = matches[0]
                print(f"  Identified temperature variable: {matches[0]}")
                break

        # Identify salinity variable
        salt_candidates = ['salt', 'salinity', 'so', 'vosaline', 'haline', 'sea_salt', 'SALT']
        for candidate in salt_candidates:
            matches = [v for v in var_names if candidate.lower() in v.lower()]
            if matches:
                vars_dict['salinity'] = matches[0]
                print(f"  Identified salinity variable: {matches[0]}")
                break

        # Identify latitude/longitude variables
        lat_candidates = ['lat', 'latitude', 'y', 'LAT', 'lat_bounds']
        lon_candidates = ['lon', 'longitude', 'x', 'LON', 'lon_bounds']

        for candidate in lat_candidates:
            matches = [v for v in var_names if candidate.lower() in v.lower()]
            if matches:
                vars_dict['latitude'] = matches[0]
                print(f"  Identified latitude variable: {matches[0]}")
                break

        for candidate in lon_candidates:
            matches = [v for v in var_names if candidate.lower() in v.lower()]
            if matches:
                vars_dict['longitude'] = matches[0]
                print(f"  Identified longitude variable: {matches[0]}")
                break

        return vars_dict

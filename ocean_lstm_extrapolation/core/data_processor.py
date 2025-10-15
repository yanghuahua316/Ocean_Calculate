#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Data processing and standardization utilities
"""

import numpy as np
from utils.nodata_handler import NodataHandler


class DataProcessor:
    """Process and standardize ocean data"""

    @staticmethod
    def standardize_data_format(data, coords, dimensions):
        """
        Standardize data format to ensure (depth, latitude, longitude)

        Args:
            data: Data array
            coords: Coordinates dictionary
            dimensions: Dimension names

        Returns:
            data: Standardized data array
            coords: Coordinates dictionary
        """
        print(f"Original data dimensions: {dimensions}")
        print(f"Original data shape: {data.shape}")

        depths = coords.get('depth', [])
        dim_info = DataProcessor.detect_data_dimension_order(data, dimensions, depths)

        # Handle time dimension if exists
        if 'time' in dim_info and len(data.shape) == 4:
            print("Time dimension detected, taking first time step")
            time_idx = dim_info['time']['index']
            data = np.take(data, 0, axis=time_idx)

            new_dim_info = {}
            for k, v in dim_info.items():
                if k != 'time':
                    if v['index'] > time_idx:
                        new_dim_info[k] = {'index': v['index'] - 1, 'size': v['size']}
                    else:
                        new_dim_info[k] = v
            dim_info = new_dim_info
            print(f"Data shape after removing time dimension: {data.shape}")

        # Ensure data is arranged as (depth, latitude, longitude)
        if len(data.shape) == 3 and all(k in dim_info for k in ['depth', 'lat', 'lon']):
            current_order = [dim_info['depth']['index'], dim_info['lat']['index'], dim_info['lon']['index']]
            target_order = [0, 1, 2]

            if current_order != target_order:
                print(f"Rearranging dimensions: {current_order} -> {target_order}")
                axes_mapping = [0, 0, 0]
                axes_mapping[0] = dim_info['depth']['index']
                axes_mapping[1] = dim_info['lat']['index']
                axes_mapping[2] = dim_info['lon']['index']

                data = np.transpose(data, axes_mapping)
                print(f"Data shape after transpose: {data.shape}")

        return data, coords

    @staticmethod
    def detect_data_dimension_order(data, dimensions, depths):
        """
        Detect data dimension order

        Args:
            data: Data array
            dimensions: Dimension names
            depths: Depth array

        Returns:
            dim_info: Dictionary with dimension information
        """
        dim_info = {}
        for i, dim in enumerate(dimensions):
            dim_lower = dim.lower()
            size = data.shape[i]

            if any(d in dim_lower for d in ['depth', 'z', 'lev', 'level']):
                dim_info['depth'] = {'index': i, 'size': size}
            elif any(d in dim_lower for d in ['lat', 'y']):
                dim_info['lat'] = {'index': i, 'size': size}
            elif any(d in dim_lower for d in ['lon', 'x']):
                dim_info['lon'] = {'index': i, 'size': size}
            elif any(d in dim_lower for d in ['time']):
                dim_info['time'] = {'index': i, 'size': size}

        # Verify depth dimension
        if 'depth' in dim_info:
            depth_size = dim_info['depth']['size']
            if depth_size != len(depths):
                for i, size in enumerate(data.shape):
                    if size == len(depths):
                        dim_info['depth'] = {'index': i, 'size': size}
                        break

        return dim_info

    @staticmethod
    def extract_data_with_auto_nodata(dataset, var_mapping, data_type, train_depth_min, train_depth_max, training_mode=False):
        """
        Extract data using automatic invalid value detection

        Args:
            dataset: xarray Dataset
            var_mapping: Variable mapping dictionary
            data_type: 'temperature' or 'salinity'
            train_depth_min: Minimum training depth
            train_depth_max: Maximum training depth
            training_mode: Boolean for training mode

        Returns:
            profiles: List of profile dictionaries
            spatial_coords: List of spatial coordinates
            nodata_value: Detected invalid value
        """
        print(f"\n=== Extracting {data_type} data (automatic invalid value detection) ===")

        depth_var = var_mapping.get('depth')
        if data_type == 'temperature':
            data_var = var_mapping.get('temperature')
        else:
            data_var = var_mapping.get('salinity')

        if not depth_var or not data_var:
            raise ValueError(f"Cannot find necessary variables: depth={depth_var}, data={data_var}")

        depths = dataset[depth_var].values
        data = dataset[data_var]

        print(f"Depth variable: {depth_var}, shape: {depths.shape}")
        print(f"Data variable: {data_var}, shape: {data.shape}")

        data_values, coords = DataProcessor.standardize_data_format(
            data.values, {'depth': depths}, data.dims
        )

        nodata_value = NodataHandler.detect_nodata_value(data_values)

        if training_mode:
            depth_mask = (depths >= train_depth_min) & (depths <= train_depth_max)
            if not np.any(depth_mask):
                raise ValueError(f"No data found in depth range {train_depth_min}m-{train_depth_max}m")

            selected_depths = depths[depth_mask]
            selected_data = data_values[depth_mask, :, :]
            print(f"Selected {len(selected_depths)} depth layers for training")
        else:
            selected_depths = depths
            selected_data = data_values

        profiles = []
        spatial_coords = []

        num_lats, num_lons = selected_data.shape[1], selected_data.shape[2]
        total_profiles = num_lats * num_lons
        valid_profiles = 0
        filled_profiles = 0
        nodata_profiles = 0

        print(f"Processing {total_profiles} profiles...")

        for i in range(num_lats):
            for j in range(num_lons):
                profile = selected_data[:, i, j]

                is_valid, reason = NodataHandler.is_valid_profile_improved(profile, nodata_value)

                if is_valid:
                    filled_profile, fill_info = NodataHandler.fill_missing_with_upper_layer(
                        profile, selected_depths, nodata_value
                    )

                    if filled_profile is not None:
                        profiles.append({
                            'depths': selected_depths.copy(),
                            'values': filled_profile,
                            'lat_idx': i,
                            'lon_idx': j,
                            'fill_info': fill_info,
                            'original_valid': np.sum(~NodataHandler.is_nodata(profile, nodata_value))
                        })
                        spatial_coords.append((i, j))
                        valid_profiles += 1

                        if "Filled:" in fill_info and not fill_info.startswith("Filled:0"):
                            filled_profiles += 1
                    else:
                        nodata_profiles += 1
                else:
                    nodata_profiles += 1

        print(f"Profile processing statistics:")
        print(f"  Total profiles: {total_profiles}")
        print(f"  Valid profiles: {valid_profiles} ({100 * valid_profiles / total_profiles:.1f}%)")
        print(f"  Profiles requiring filling: {filled_profiles}")
        print(f"  Invalid profiles: {nodata_profiles} ({100 * nodata_profiles / total_profiles:.1f}%)")
        print(f"  Detected invalid value: {nodata_value}")

        return profiles, spatial_coords, nodata_value

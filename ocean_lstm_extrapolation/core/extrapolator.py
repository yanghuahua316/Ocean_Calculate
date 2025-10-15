#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LSTM-based extrapolation engine for ocean temperature and salinity data
"""

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm


class Extrapolator:
    """LSTM-based extrapolator for ocean data"""

    def __init__(self, temp_model, salt_model, scalers, device, multi_gpu, config):
        """
        Initialize extrapolator

        Args:
            temp_model: Trained temperature model
            salt_model: Trained salinity model
            scalers: ScalerManager object
            device: torch device
            multi_gpu: Boolean for multi-GPU
            config: Config object
        """
        self.temp_model = temp_model
        self.salt_model = salt_model
        self.scalers = scalers
        self.device = device
        self.multi_gpu = multi_gpu
        self.config = config

        self.temp_model.eval()
        self.salt_model.eval()

    def predict_batch_changes(self, model, X_batch, depths_batch, base_scaler, change_scaler):
        """
        Predict changes for a batch

        Args:
            model: Trained model
            X_batch: Input batch data
            depths_batch: Depth batch data
            base_scaler: Base value scaler
            change_scaler: Change scaler

        Returns:
            predictions: Predicted changes (original scale)
        """
        # Normalize inputs
        X_scaled = base_scaler.transform(X_batch.reshape(-1, 1)).reshape(X_batch.shape)
        depths_scaled = self.scalers.unified_depth_scaler.transform(depths_batch.reshape(-1, 1)).reshape(depths_batch.shape)

        # Combine features
        X_combined = np.stack([X_scaled, depths_scaled], axis=-1)

        # Convert to tensor
        X_tensor = torch.FloatTensor(X_combined).to(self.device)

        # Predict
        with torch.no_grad():
            predictions_scaled = model(X_tensor).cpu().numpy().squeeze()

        # Inverse normalization
        predictions = change_scaler.inverse_transform(predictions_scaled.reshape(-1, 1)).ravel()

        return predictions

    def extrapolate_change_with_boundary_continuity_optimized(self, profile_2008, data_type,
                                                               target_depth, depth_interval,
                                                               sequence_length=8):
        """
        Extrapolate single profile with boundary continuity

        Args:
            profile_2008: 2008 baseline profile
            data_type: 'temperature' or 'salinity'
            target_depth: Target depth (m)
            depth_interval: Depth interval (m)
            sequence_length: Sequence length

        Returns:
            extrapolated_profile: Extrapolated profile dictionary
        """
        current_depths = list(profile_2008['depths'])
        current_values = list(profile_2008['values'])

        if data_type == 'temperature':
            model = self.temp_model
            base_scaler = self.scalers.unified_temp_scaler
            change_scaler = self.scalers.temp_change_scaler
            boundary_info = self.scalers.boundary_data['temperature']
        else:
            model = self.salt_model
            base_scaler = self.scalers.unified_salt_scaler
            change_scaler = self.scalers.salt_change_scaler
            boundary_info = self.scalers.boundary_data['salinity']

        max_current_depth = current_depths[-1]

        if max_current_depth >= target_depth:
            return {
                'depths': np.array(current_depths),
                'values': np.array(current_values),
                'extrapolated': False
            }

        # Generate extrapolation depths
        extrapolation_depths = []
        next_depth = max_current_depth + depth_interval

        while next_depth <= target_depth:
            extrapolation_depths.append(next_depth)
            next_depth += depth_interval

        if not extrapolation_depths:
            return {
                'depths': np.array(current_depths),
                'values': np.array(current_values),
                'extrapolated': False
            }

        # Prepare batch prediction
        batch_X = []
        batch_depths = []

        for ext_depth in extrapolation_depths:
            if len(current_values) < sequence_length:
                seq = current_values.copy()
                seq_depths = current_depths.copy()

                while len(seq) < sequence_length:
                    seq.insert(0, seq[0])
                    seq_depths.insert(0, seq_depths[0] - depth_interval)
            else:
                seq = current_values[-sequence_length:]
                seq_depths = current_depths[-sequence_length:]

            batch_X.append(seq)
            batch_depths.append(seq_depths)

        batch_X = np.array(batch_X)
        batch_depths = np.array(batch_depths)

        # Batch prediction
        predicted_changes = self.predict_batch_changes(
            model, batch_X, batch_depths, base_scaler, change_scaler
        )

        # Apply boundary continuity constraints
        boundary_mean_change = boundary_info['mean_change']
        boundary_std_change = boundary_info['std_change']

        for i, ext_depth in enumerate(extrapolation_depths):
            predicted_change = predicted_changes[i]

            # Boundary continuity control
            depth_ratio = (ext_depth - max_current_depth) / (target_depth - max_current_depth)
            depth_ratio = min(depth_ratio, 1.0)

            # Progressive decay to boundary change
            decay_factor = np.exp(-3 * depth_ratio)
            adjusted_change = predicted_change * decay_factor + boundary_mean_change * (1 - decay_factor)

            # Limit change amplitude
            max_allowed_change = boundary_std_change * 2
            adjusted_change = np.clip(adjusted_change, -max_allowed_change, max_allowed_change)

            # Apply change
            base_value = current_values[-1]
            new_value = base_value + adjusted_change

            # Deep layer constraints
            if data_type == 'temperature':
                if ext_depth > 7000:
                    new_value = max(new_value, 0.5)
                    new_value = min(new_value, 3.0)
            else:  # salinity
                if ext_depth > 7000:
                    new_value = max(new_value, 34.5)
                    new_value = min(new_value, 35.0)

            current_depths.append(ext_depth)
            current_values.append(new_value)

        return {
            'depths': np.array(current_depths),
            'values': np.array(current_values),
            'extrapolated': True,
            'extrapolation_start_depth': max_current_depth,
            'extrapolation_points': len(extrapolation_depths)
        }

    def extrapolate_all_profiles_optimized(self, profiles_2008, spatial_coords, data_type,
                                            target_depth, depth_interval):
        """
        Extrapolate all profiles

        Args:
            profiles_2008: List of 2008 profiles
            spatial_coords: List of spatial coordinates
            data_type: 'temperature' or 'salinity'
            target_depth: Target depth (m)
            depth_interval: Depth interval (m)

        Returns:
            extrapolated_profiles: List of extrapolated profiles
        """
        print(f"\nExtrapolating {data_type} profiles to {target_depth}m...")
        print(f"Total profiles to process: {len(profiles_2008)}")

        extrapolated_profiles = []

        for profile in tqdm(profiles_2008, desc=f"Extrapolating {data_type}"):
            result = self.extrapolate_change_with_boundary_continuity_optimized(
                profile, data_type, target_depth, depth_interval
            )
            extrapolated_profiles.append(result)

        extrapolated_count = sum(1 for p in extrapolated_profiles if p.get('extrapolated', False))

        print(f"{data_type} extrapolation complete:")
        print(f"  Successfully extrapolated profiles: {extrapolated_count}/{len(profiles_2008)}")
        print(f"  Profiles not requiring extrapolation: {len(profiles_2008) - extrapolated_count}")

        return extrapolated_profiles

    def create_extrapolated_dataset(self, extrapolated_profiles, spatial_coords, data_shape, nodata_value):
        """
        Create extrapolated dataset from profiles

        Args:
            extrapolated_profiles: List of extrapolated profiles
            spatial_coords: List of spatial coordinates
            data_shape: Original data shape
            nodata_value: Invalid data value

        Returns:
            extrapolated_depths: Depth array
            extrapolated_data: Data array (depth, lat, lon)
        """
        if not extrapolated_profiles:
            raise ValueError("No extrapolated profiles available")

        # Get depth array from first profile
        extrapolated_depths = extrapolated_profiles[0]['depths']

        # Create data array
        num_depths = len(extrapolated_depths)
        num_lats, num_lons = data_shape[1], data_shape[2]

        extrapolated_data = np.full((num_depths, num_lats, num_lons), nodata_value, dtype=np.float32)

        # Fill data
        for profile, (lat_idx, lon_idx) in zip(extrapolated_profiles, spatial_coords):
            extrapolated_data[:, lat_idx, lon_idx] = profile['values']

        print(f"Extrapolated dataset shape: {extrapolated_data.shape}")
        print(f"Depth range: {extrapolated_depths.min():.1f} - {extrapolated_depths.max():.1f}m")
        print(f"Depth layers: {num_depths}")

        return extrapolated_depths, extrapolated_data

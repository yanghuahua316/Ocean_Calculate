#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Scaler management for data normalization
"""

import numpy as np
from sklearn.preprocessing import MinMaxScaler


class ScalerManager:
    """Manage scalers for temperature, salinity, and depth normalization"""

    def __init__(self):
        """Initialize scaler manager"""
        self.unified_temp_scaler = None
        self.unified_salt_scaler = None
        self.unified_depth_scaler = None
        self.temp_change_scaler = None
        self.salt_change_scaler = None
        self.boundary_data = {}

    def create_unified_scalers(self, temp_2008_profiles, temp_2024_profiles,
                               salt_2008_profiles, salt_2024_profiles):
        """
        Create unified scalers for temperature change prediction

        Args:
            temp_2008_profiles: 2008 temperature profiles
            temp_2024_profiles: 2024 temperature profiles
            salt_2008_profiles: 2008 salinity profiles
            salt_2024_profiles: 2024 salinity profiles
        """
        print("\n=== Creating temperature change prediction scalers ===")

        # Ensure data correspondence matching
        if len(temp_2008_profiles) != len(temp_2024_profiles):
            min_profiles = min(len(temp_2008_profiles), len(temp_2024_profiles))
            temp_2008_profiles = temp_2008_profiles[:min_profiles]
            temp_2024_profiles = temp_2024_profiles[:min_profiles]
            print(f"Adjusted temperature profile count to: {min_profiles}")

        if len(salt_2008_profiles) != len(salt_2024_profiles):
            min_profiles = min(len(salt_2008_profiles), len(salt_2024_profiles))
            salt_2008_profiles = salt_2008_profiles[:min_profiles]
            salt_2024_profiles = salt_2024_profiles[:min_profiles]
            print(f"Adjusted salinity profile count to: {min_profiles}")

        # Create 2008 baseline temperature scaler
        print("\nCreating 2008 baseline temperature scaler...")
        all_temp_2008_values = []
        for profile in temp_2008_profiles:
            all_temp_2008_values.extend(profile['values'])

        all_temp_2008_values = np.array(all_temp_2008_values)
        all_temp_2008_values = all_temp_2008_values[~np.isnan(all_temp_2008_values)]

        print(f"  2008 temperature data range: {all_temp_2008_values.min():.4f} - {all_temp_2008_values.max():.4f} C")
        print(f"  2008 temperature data point count: {len(all_temp_2008_values)}")

        self.unified_temp_scaler = MinMaxScaler(feature_range=(0, 1))
        self.unified_temp_scaler.fit(all_temp_2008_values.reshape(-1, 1))

        # Create 2008 baseline salinity scaler
        print("\nCreating 2008 baseline salinity scaler...")
        all_salt_2008_values = []
        for profile in salt_2008_profiles:
            all_salt_2008_values.extend(profile['values'])

        all_salt_2008_values = np.array(all_salt_2008_values)
        all_salt_2008_values = all_salt_2008_values[~np.isnan(all_salt_2008_values)]

        print(f"  2008 salinity data range: {all_salt_2008_values.min():.4f} - {all_salt_2008_values.max():.4f}")
        print(f"  2008 salinity data point count: {len(all_salt_2008_values)}")

        self.unified_salt_scaler = MinMaxScaler(feature_range=(0, 1))
        self.unified_salt_scaler.fit(all_salt_2008_values.reshape(-1, 1))

        # Calculate temperature changes and create change scaler
        print("\nCreating temperature change scaler...")
        all_temp_changes = []
        for prof_2008, prof_2024 in zip(temp_2008_profiles, temp_2024_profiles):
            if np.array_equal(prof_2008['depths'], prof_2024['depths']):
                temp_change = np.array(prof_2024['values']) - np.array(prof_2008['values'])
                all_temp_changes.extend(temp_change)

        all_temp_changes = np.array(all_temp_changes)
        all_temp_changes = all_temp_changes[~np.isnan(all_temp_changes)]

        print(f"  Temperature change range: {all_temp_changes.min():.6f} - {all_temp_changes.max():.6f} C")
        print(f"  Temperature change average: {all_temp_changes.mean():.6f} C")
        print(f"  Temperature change data point count: {len(all_temp_changes)}")

        self.temp_change_scaler = MinMaxScaler(feature_range=(-1, 1))
        self.temp_change_scaler.fit(all_temp_changes.reshape(-1, 1))

        # Calculate salinity changes and create change scaler
        print("\nCreating salinity change scaler...")
        all_salt_changes = []
        for prof_2008, prof_2024 in zip(salt_2008_profiles, salt_2024_profiles):
            if np.array_equal(prof_2008['depths'], prof_2024['depths']):
                salt_change = np.array(prof_2024['values']) - np.array(prof_2008['values'])
                all_salt_changes.extend(salt_change)

        all_salt_changes = np.array(all_salt_changes)
        all_salt_changes = all_salt_changes[~np.isnan(all_salt_changes)]

        print(f"  Salinity change range: {all_salt_changes.min():.6f} - {all_salt_changes.max():.6f}")
        print(f"  Salinity change average: {all_salt_changes.mean():.6f}")
        print(f"  Salinity change data point count: {len(all_salt_changes)}")

        self.salt_change_scaler = MinMaxScaler(feature_range=(-1, 1))
        self.salt_change_scaler.fit(all_salt_changes.reshape(-1, 1))

        # Create depth scaler
        print("\nCreating depth scaler...")
        all_depth_values = []
        for profile in temp_2008_profiles + salt_2008_profiles:
            all_depth_values.extend(profile['depths'])

        all_depth_values = np.array(all_depth_values)
        print(f"  Depth range: {all_depth_values.min():.1f} - {all_depth_values.max():.1f}m")

        self.unified_depth_scaler = MinMaxScaler(feature_range=(0, 1))
        self.unified_depth_scaler.fit(all_depth_values.reshape(-1, 1))

        # Store boundary data
        self.store_boundary_data(temp_2008_profiles, temp_2024_profiles, salt_2008_profiles, salt_2024_profiles)

        print("Temperature change prediction scalers created successfully")

    def store_boundary_data(self, temp_2008_profiles, temp_2024_profiles, salt_2008_profiles, salt_2024_profiles, boundary_depth=6000, tolerance=200):
        """
        Store boundary data for continuity checking

        Args:
            temp_2008_profiles: 2008 temperature profiles
            temp_2024_profiles: 2024 temperature profiles
            salt_2008_profiles: 2008 salinity profiles
            salt_2024_profiles: 2024 salinity profiles
            boundary_depth: Boundary depth in meters
            tolerance: Tolerance in meters
        """
        print("\n=== Storing boundary data ===")

        temp_boundary_2008 = []
        temp_boundary_2024 = []
        temp_boundary_changes = []

        for prof_2008, prof_2024 in zip(temp_2008_profiles, temp_2024_profiles):
            depths = prof_2008['depths']
            values_2008 = prof_2008['values']
            values_2024 = prof_2024['values']

            depth_diff = np.abs(depths - boundary_depth)
            closest_idx = np.argmin(depth_diff)

            if depth_diff[closest_idx] <= tolerance:
                temp_boundary_2008.append(values_2008[closest_idx])
                temp_boundary_2024.append(values_2024[closest_idx])
                temp_boundary_changes.append(values_2024[closest_idx] - values_2008[closest_idx])

        salt_boundary_2008 = []
        salt_boundary_2024 = []
        salt_boundary_changes = []

        for prof_2008, prof_2024 in zip(salt_2008_profiles, salt_2024_profiles):
            depths = prof_2008['depths']
            values_2008 = prof_2008['values']
            values_2024 = prof_2024['values']

            depth_diff = np.abs(depths - boundary_depth)
            closest_idx = np.argmin(depth_diff)

            if depth_diff[closest_idx] <= tolerance:
                salt_boundary_2008.append(values_2008[closest_idx])
                salt_boundary_2024.append(values_2024[closest_idx])
                salt_boundary_changes.append(values_2024[closest_idx] - values_2008[closest_idx])

        self.boundary_data = {
            'temperature': {
                'depth': boundary_depth,
                'values_2008': np.array(temp_boundary_2008),
                'values_2024': np.array(temp_boundary_2024),
                'changes': np.array(temp_boundary_changes),
                'mean_2008': np.mean(temp_boundary_2008),
                'mean_2024': np.mean(temp_boundary_2024),
                'mean_change': np.mean(temp_boundary_changes),
                'std_change': np.std(temp_boundary_changes)
            },
            'salinity': {
                'depth': boundary_depth,
                'values_2008': np.array(salt_boundary_2008),
                'values_2024': np.array(salt_boundary_2024),
                'changes': np.array(salt_boundary_changes),
                'mean_2008': np.mean(salt_boundary_2008),
                'mean_2024': np.mean(salt_boundary_2024),
                'mean_change': np.mean(salt_boundary_changes),
                'std_change': np.std(salt_boundary_changes)
            }
        }

        print(f"Temperature boundary data({boundary_depth}m vicinity):")
        print(f"  Average 2008 value: {self.boundary_data['temperature']['mean_2008']:.6f} C")
        print(f"  Average change: {self.boundary_data['temperature']['mean_change']:.6f} C")

        print(f"Salinity boundary data({boundary_depth}m vicinity):")
        print(f"  Average 2008 value: {self.boundary_data['salinity']['mean_2008']:.6f}")
        print(f"  Average change: {self.boundary_data['salinity']['mean_change']:.6f}")

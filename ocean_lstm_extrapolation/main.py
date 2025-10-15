#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Main program for LSTM-based ocean data extrapolation

This program uses LSTM neural networks to extrapolate ocean temperature and salinity
data from 6000m to 10000m depth based on historical change patterns.
"""

import os
import torch
from config import Config
from utils.gpu_config import configure_gpu
from utils.file_io import save_extrapolated_nc
from core.data_loader import DataLoader
from core.data_processor import DataProcessor
from core.scaler_manager import ScalerManager
from core.extrapolator import Extrapolator
from training.data_preparation import DataPreparation
from training.trainer import Trainer


class OptimizedTemperatureChangeLSTMExtrapolator:
    """LSTM-based extrapolator for ocean temperature and salinity data"""

    def __init__(self, config=None):
        """
        Initialize extrapolator

        Args:
            config: Config object (optional)
        """
        self.config = config if config is not None else Config()
        self.device, self.multi_gpu = configure_gpu()

        # Data storage
        self.temp_2008_profiles = None
        self.temp_2024_profiles = None
        self.salt_2008_profiles = None
        self.salt_2024_profiles = None
        self.temp_spatial_coords = None
        self.salt_spatial_coords = None
        self.temp_nodata_value = None
        self.salt_nodata_value = None
        self.temp_data_shape = None
        self.salt_data_shape = None

        # Models and scalers
        self.scalers = ScalerManager()
        self.temp_model = None
        self.salt_model = None
        self.extrapolator = None

        # Training history
        self.temp_history = None
        self.salt_history = None

    def load_data(self):
        """Load training data"""
        print("\n" + "=" * 80)
        print("STEP 1: Loading data files")
        print("=" * 80)

        # Load NetCDF files
        temp_2008_ds = DataLoader.load_nc_files_optimized(self.config.FILE_PATHS['temp_2008'])
        temp_2024_ds = DataLoader.load_nc_files_optimized(self.config.FILE_PATHS['temp_2024'])
        salt_2008_ds = DataLoader.load_nc_files_optimized(self.config.FILE_PATHS['salt_2008'])
        salt_2024_ds = DataLoader.load_nc_files_optimized(self.config.FILE_PATHS['salt_2024'])

        # Identify variables
        temp_var_mapping = DataLoader.identify_variables_enhanced(temp_2008_ds)
        salt_var_mapping = DataLoader.identify_variables_enhanced(salt_2008_ds)

        # Extract data
        self.temp_2008_profiles, self.temp_spatial_coords, self.temp_nodata_value = \
            DataProcessor.extract_data_with_auto_nodata(
                temp_2008_ds, temp_var_mapping, 'temperature',
                self.config.TRAIN_DEPTH_MIN, self.config.TRAIN_DEPTH_MAX, training_mode=True
            )

        temp_2024_profiles_full, _, _ = DataProcessor.extract_data_with_auto_nodata(
            temp_2024_ds, temp_var_mapping, 'temperature',
            self.config.TRAIN_DEPTH_MIN, self.config.TRAIN_DEPTH_MAX, training_mode=True
        )

        self.salt_2008_profiles, self.salt_spatial_coords, self.salt_nodata_value = \
            DataProcessor.extract_data_with_auto_nodata(
                salt_2008_ds, salt_var_mapping, 'salinity',
                self.config.TRAIN_DEPTH_MIN, self.config.TRAIN_DEPTH_MAX, training_mode=True
            )

        salt_2024_profiles_full, _, _ = DataProcessor.extract_data_with_auto_nodata(
            salt_2024_ds, salt_var_mapping, 'salinity',
            self.config.TRAIN_DEPTH_MIN, self.config.TRAIN_DEPTH_MAX, training_mode=True
        )

        # Align profile counts
        min_temp_profiles = min(len(self.temp_2008_profiles), len(temp_2024_profiles_full))
        self.temp_2008_profiles = self.temp_2008_profiles[:min_temp_profiles]
        self.temp_2024_profiles = temp_2024_profiles_full[:min_temp_profiles]

        min_salt_profiles = min(len(self.salt_2008_profiles), len(salt_2024_profiles_full))
        self.salt_2008_profiles = self.salt_2008_profiles[:min_salt_profiles]
        self.salt_2024_profiles = salt_2024_profiles_full[:min_salt_profiles]

        print(f"\nData loading complete:")
        print(f"  Temperature profiles: {len(self.temp_2008_profiles)}")
        print(f"  Salinity profiles: {len(self.salt_2008_profiles)}")

        # Store data shapes
        depth_var = temp_var_mapping.get('depth')
        temp_var = temp_var_mapping.get('temperature')
        data_values, _ = DataProcessor.standardize_data_format(
            temp_2008_ds[temp_var].values, {'depth': temp_2008_ds[depth_var].values},
            temp_2008_ds[temp_var].dims
        )
        self.temp_data_shape = data_values.shape

        depth_var = salt_var_mapping.get('depth')
        salt_var = salt_var_mapping.get('salinity')
        data_values, _ = DataProcessor.standardize_data_format(
            salt_2008_ds[salt_var].values, {'depth': salt_2008_ds[depth_var].values},
            salt_2008_ds[salt_var].dims
        )
        self.salt_data_shape = data_values.shape

    def prepare_scalers(self):
        """Create data scalers"""
        print("\n" + "=" * 80)
        print("STEP 2: Creating data scalers")
        print("=" * 80)

        self.scalers.create_unified_scalers(
            self.temp_2008_profiles, self.temp_2024_profiles,
            self.salt_2008_profiles, self.salt_2024_profiles
        )

    def prepare_training_data(self):
        """Prepare training data"""
        print("\n" + "=" * 80)
        print("STEP 3: Preparing training data")
        print("=" * 80)

        training_data = DataPreparation.prepare_change_prediction_training_data(
            self.temp_2008_profiles, self.temp_2024_profiles,
            self.salt_2008_profiles, self.salt_2024_profiles,
            sequence_length=self.config.SEQUENCE_LENGTH
        )

        return training_data

    def train_models(self, training_data):
        """Train LSTM models"""
        print("\n" + "=" * 80)
        print("STEP 4: Training LSTM models")
        print("=" * 80)

        # Train temperature model
        self.temp_model, self.temp_history = Trainer.train_change_prediction_model(
            'temperature', training_data, self.scalers,
            self.device, self.multi_gpu, self.config
        )

        # Train salinity model
        self.salt_model, self.salt_history = Trainer.train_change_prediction_model(
            'salinity', training_data, self.scalers,
            self.device, self.multi_gpu, self.config
        )

        print("\nModel training complete")

    def extrapolate_data(self):
        """Extrapolate data to target depth"""
        print("\n" + "=" * 80)
        print("STEP 5: Extrapolating data")
        print("=" * 80)

        # Create extrapolator
        self.extrapolator = Extrapolator(
            self.temp_model, self.salt_model, self.scalers,
            self.device, self.multi_gpu, self.config
        )

        # Extrapolate temperature
        temp_extrapolated_profiles = self.extrapolator.extrapolate_all_profiles_optimized(
            self.temp_2008_profiles, self.temp_spatial_coords, 'temperature',
            self.config.TARGET_DEPTH, self.config.DEPTH_INTERVAL
        )

        # Extrapolate salinity
        salt_extrapolated_profiles = self.extrapolator.extrapolate_all_profiles_optimized(
            self.salt_2008_profiles, self.salt_spatial_coords, 'salinity',
            self.config.TARGET_DEPTH, self.config.DEPTH_INTERVAL
        )

        # Create datasets
        temp_depths, temp_data = self.extrapolator.create_extrapolated_dataset(
            temp_extrapolated_profiles, self.temp_spatial_coords,
            self.temp_data_shape, self.temp_nodata_value
        )

        salt_depths, salt_data = self.extrapolator.create_extrapolated_dataset(
            salt_extrapolated_profiles, self.salt_spatial_coords,
            self.salt_data_shape, self.salt_nodata_value
        )

        return temp_depths, temp_data, salt_depths, salt_data

    def save_results(self, temp_depths, temp_data, salt_depths, salt_data):
        """Save extrapolation results"""
        print("\n" + "=" * 80)
        print("STEP 6: Saving results")
        print("=" * 80)

        # Save temperature
        save_extrapolated_nc(
            self.config.FILE_PATHS['temp_output'],
            temp_depths, temp_data,
            'temperature', self.temp_nodata_value,
            self.config.TARGET_DEPTH
        )

        # Save salinity
        save_extrapolated_nc(
            self.config.FILE_PATHS['salt_output'],
            salt_depths, salt_data,
            'salinity', self.salt_nodata_value,
            self.config.TARGET_DEPTH
        )

        print("\nAll results saved successfully")

    def run(self):
        """Run complete extrapolation pipeline"""
        print("\n" + "=" * 80)
        print("LSTM-based Ocean Data Extrapolation System")
        print("=" * 80)
        print(f"Target depth: {self.config.TARGET_DEPTH}m")
        print(f"Depth interval: {self.config.DEPTH_INTERVAL}m")
        print(f"Training depth range: {self.config.TRAIN_DEPTH_MIN}m - {self.config.TRAIN_DEPTH_MAX}m")

        # Execute pipeline
        self.load_data()
        self.prepare_scalers()
        training_data = self.prepare_training_data()
        self.train_models(training_data)
        temp_depths, temp_data, salt_depths, salt_data = self.extrapolate_data()
        self.save_results(temp_depths, temp_data, salt_depths, salt_data)

        print("\n" + "=" * 80)
        print("Extrapolation pipeline completed successfully")
        print("=" * 80)


def main():
    """Main entry point"""
    try:
        extrapolator = OptimizedTemperatureChangeLSTMExtrapolator()
        extrapolator.run()
    except Exception as e:
        print(f"\nError occurred: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    exit(main())

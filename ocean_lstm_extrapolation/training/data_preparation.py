#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Training data preparation utilities
"""

import numpy as np


class DataPreparation:
    """Prepare training data for LSTM models"""

    @staticmethod
    def prepare_change_prediction_training_data(temp_2008_profiles, temp_2024_profiles,
                                                salt_2008_profiles, salt_2024_profiles,
                                                sequence_length=8):
        """
        Prepare training data for temperature/salinity change prediction

        Args:
            temp_2008_profiles: 2008 temperature profiles
            temp_2024_profiles: 2024 temperature profiles
            salt_2008_profiles: 2008 salinity profiles
            salt_2024_profiles: 2024 salinity profiles
            sequence_length: Sequence length for LSTM

        Returns:
            Dictionary with 'temp' and 'salt' training data
        """
        print(f"Preparing change prediction training data (sequence length: {sequence_length})...")

        # Temperature change data
        temp_X, temp_y, temp_depths_X, temp_depths_y = [], [], [], []

        for prof_2008, prof_2024 in zip(temp_2008_profiles, temp_2024_profiles):
            if not np.array_equal(prof_2008['depths'], prof_2024['depths']):
                continue

            values_2008 = prof_2008['values']
            values_2024 = prof_2024['values']
            depths = prof_2008['depths']

            temp_changes = np.array(values_2024) - np.array(values_2008)

            if len(values_2008) <= sequence_length:
                continue

            for i in range(len(values_2008) - sequence_length):
                seq_X = values_2008[i:i + sequence_length]
                seq_y = temp_changes[i + sequence_length]
                depth_X = depths[i:i + sequence_length]
                depth_y = depths[i + sequence_length]

                if not np.any(np.isnan(seq_X)) and not np.isnan(seq_y):
                    temp_X.append(seq_X)
                    temp_y.append(seq_y)
                    temp_depths_X.append(depth_X)
                    temp_depths_y.append(depth_y)

        # Salinity change data
        salt_X, salt_y, salt_depths_X, salt_depths_y = [], [], [], []

        for prof_2008, prof_2024 in zip(salt_2008_profiles, salt_2024_profiles):
            if not np.array_equal(prof_2008['depths'], prof_2024['depths']):
                continue

            values_2008 = prof_2008['values']
            values_2024 = prof_2024['values']
            depths = prof_2008['depths']

            salt_changes = np.array(values_2024) - np.array(values_2008)

            if len(values_2008) <= sequence_length:
                continue

            for i in range(len(values_2008) - sequence_length):
                seq_X = values_2008[i:i + sequence_length]
                seq_y = salt_changes[i + sequence_length]
                depth_X = depths[i:i + sequence_length]
                depth_y = depths[i + sequence_length]

                if not np.any(np.isnan(seq_X)) and not np.isnan(seq_y):
                    salt_X.append(seq_X)
                    salt_y.append(seq_y)
                    salt_depths_X.append(depth_X)
                    salt_depths_y.append(depth_y)

        print(f"Temperature change training sequences: {len(temp_X)}")
        print(f"Salinity change training sequences: {len(salt_X)}")

        if len(temp_X) == 0 or len(salt_X) == 0:
            raise ValueError("Cannot generate valid change prediction training sequences!")

        return {
            'temp': (np.array(temp_X), np.array(temp_y), np.array(temp_depths_X), np.array(temp_depths_y)),
            'salt': (np.array(salt_X), np.array(salt_y), np.array(salt_depths_X), np.array(salt_depths_y))
        }

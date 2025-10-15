#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Utilities for handling invalid/missing data values
"""

import numpy as np


class NodataHandler:
    """Handler for detecting and processing invalid data values"""

    @staticmethod
    def detect_nodata_value(data):
        """
        Automatically detect invalid values

        Args:
            data: numpy array

        Returns:
            nodata_value: Detected invalid value or None
        """
        print("Automatically detecting invalid values...")

        flat_data = data.flatten()
        valid_data = flat_data[~np.isnan(flat_data)]

        if len(valid_data) == 0:
            print("All data are NaN, unable to detect invalid values")
            return None

        unique_vals, counts = np.unique(valid_data, return_counts=True)

        print(f"Data value range: {np.min(valid_data):.3f} ~ {np.max(valid_data):.3f}")
        print(f"Number of unique values: {len(unique_vals)}")

        candidates = []
        total_points = len(valid_data)

        # Check common invalid values
        special_values = [999, -999, 9999, -9999, 99999, -99999, 999.0, -999.0,
                         9.969209968386869e+36, -9.969209968386869e+36,
                         1e20, -1e20, 3.4028235e+38, -3.4028235e+38]

        for special_val in special_values:
            matches = np.abs(unique_vals - special_val) < 1e-6
            if np.any(matches):
                match_idx = np.where(matches)[0][0]
                count = counts[match_idx]
                ratio = count / total_points
                candidates.append((unique_vals[match_idx], count, ratio, 'special'))

        # Check abnormally frequent values
        for val, count in zip(unique_vals, counts):
            ratio = count / total_points
            if ratio > 0.05:
                candidates.append((val, count, ratio, 'frequent'))

        if not candidates:
            print("No obvious invalid values detected")
            return None

        # Select the most likely invalid value
        special_candidates = [c for c in candidates if c[3] == 'special']
        if special_candidates:
            best_candidate = max(special_candidates, key=lambda x: x[2])
        else:
            best_candidate = max(candidates, key=lambda x: x[2])

        nodata_value = best_candidate[0]
        print(f"Detected invalid value: {nodata_value} (appears {best_candidate[1]} times, ratio {best_candidate[2]:.3f})")

        return nodata_value

    @staticmethod
    def is_nodata(value, nodata_value):
        """
        Check if value is invalid

        Args:
            value: Value to check
            nodata_value: Invalid value threshold

        Returns:
            Boolean or array of booleans
        """
        if nodata_value is None:
            return np.isnan(value)

        if np.isscalar(value):
            return np.isnan(value) or abs(value - nodata_value) < 1e-6
        else:
            return np.isnan(value) | (np.abs(value - nodata_value) < 1e-6)

    @staticmethod
    def fill_missing_with_upper_layer(profile_values, depths, nodata_value=None):
        """
        Fill missing values by looking upward

        Args:
            profile_values: Profile values array
            depths: Depth array
            nodata_value: Invalid value threshold

        Returns:
            filled_profile: Filled profile array
            fill_info: Information string about filling
        """
        filled_profile = profile_values.copy()

        invalid_mask = NodataHandler.is_nodata(filled_profile, nodata_value)
        original_valid_count = np.sum(~invalid_mask)

        if original_valid_count == 0:
            return None, "All values are invalid"

        # Fill from deep to shallow
        for i in range(len(filled_profile)):
            if invalid_mask[i]:
                # Look upward for valid value
                found_replacement = False
                for j in range(i-1, -1, -1):
                    if not invalid_mask[j]:
                        filled_profile[i] = filled_profile[j]
                        found_replacement = True
                        break

                # If not found upward, try downward
                if not found_replacement:
                    for j in range(i+1, len(filled_profile)):
                        if not invalid_mask[j]:
                            filled_profile[i] = filled_profile[j]
                            found_replacement = True
                            break

        final_invalid_mask = NodataHandler.is_nodata(filled_profile, nodata_value)
        final_valid_count = np.sum(~final_invalid_mask)

        if final_valid_count == 0:
            return None, "All invalid after filling"

        filled_count = np.sum(invalid_mask) - np.sum(final_invalid_mask)

        return filled_profile, f"Original valid:{original_valid_count}, Filled:{filled_count}, Final valid:{final_valid_count}"

    @staticmethod
    def is_valid_profile_improved(profile_values, nodata_value=None, min_valid_points=1):
        """
        Improved profile validity check

        Args:
            profile_values: Profile values array
            nodata_value: Invalid value threshold
            min_valid_points: Minimum valid points required

        Returns:
            is_valid: Boolean
            reason: Reason string
        """
        invalid_mask = NodataHandler.is_nodata(profile_values, nodata_value)
        valid_count = np.sum(~invalid_mask)

        if valid_count < min_valid_points:
            return False, f"Insufficient valid data points: {valid_count}/{min_valid_points}"

        return True, f"Valid data points: {valid_count}/{len(profile_values)}"

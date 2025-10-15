"""Thermal expansion coefficient calculation - Based on TEOS-10 standard"""

import logging
import numpy as np
import gsw

logger = logging.getLogger(__name__)


class ThermalExpansionCalculator:
    """Thermal expansion calculator - Uses GSW-TEOS10 standard"""

    def calculate(
        self,
        temp_2008: np.ndarray,
        temp_2024: np.ndarray,
        salt_2008: np.ndarray,
        salt_2024: np.ndarray,
        depth: float,
        volumes: np.ndarray,
        lats: np.ndarray,
        lons: np.ndarray
    ) -> np.ndarray:
        """Calculate volume change due to thermal expansion

        Args:
            temp_2008: Temperature data for 2008
            temp_2024: Temperature data for 2024
            salt_2008: Salinity data for 2008
            salt_2024: Salinity data for 2024
            depth: Depth in meters
            volumes: Volume array
            lats: Latitude array
            lons: Longitude array

        Returns:
            Volume change array
        """
        try:
            # Ensure data contiguity
            temp_2008 = np.ascontiguousarray(temp_2008)
            temp_2024 = np.ascontiguousarray(temp_2024)
            salt_2008 = np.ascontiguousarray(salt_2008)
            salt_2024 = np.ascontiguousarray(salt_2024)
            volumes = np.ascontiguousarray(volumes)

            # Create valid data mask
            valid_mask = (
                (~np.isnan(temp_2008)) &
                (~np.isnan(temp_2024)) &
                (~np.isnan(salt_2008)) &
                (~np.isnan(salt_2024)) &
                (volumes > 0)
            )

            if not np.any(valid_mask):
                return np.zeros_like(volumes, dtype=np.float32)

            # Prepare coordinate grid
            lon_grid, lat_grid = np.meshgrid(lons, lats)

            # Pressure (dbar, approximately equal to depth in meters)
            pressure = np.full_like(temp_2008, depth)

            # TEOS-10 standard calculation

            # 1. Absolute Salinity
            SA_2008 = salt_2008
            SA_2024 = salt_2024

            # 2. Conservative Temperature
            CT_2008 = gsw.CT_from_t(SA_2008, temp_2008, pressure)
            CT_2024 = gsw.CT_from_t(SA_2024, temp_2024, pressure)

            # 3. Thermal Expansion Coefficient
            alpha_2008 = gsw.alpha(SA_2008, CT_2008, pressure)
            alpha_2024 = gsw.alpha(SA_2024, CT_2024, pressure)

            # 4. Mean thermal expansion coefficient
            alpha_mean = (alpha_2008 + alpha_2024) / 2

            # 5. Conservative temperature change
            dCT = CT_2024 - CT_2008

            # 6. Calculate volume change
            # Delta V = V * alpha * Delta T
            volume_changes = np.where(
                valid_mask,
                volumes * alpha_mean * dCT,
                0.0
            )

            # Handle outliers
            volume_changes = np.nan_to_num(
                volume_changes,
                nan=0.0,
                posinf=0.0,
                neginf=0.0
            )

            return volume_changes.astype(np.float32)

        except Exception as e:
            logger.error(f"Thermal expansion calculation failed: {e}")
            return np.zeros_like(volumes, dtype=np.float32)

    def validate_inputs(
        self,
        temp_2008: np.ndarray,
        temp_2024: np.ndarray,
        salt_2008: np.ndarray,
        salt_2024: np.ndarray
    ) -> bool:
        """Validate input data reasonableness

        Args:
            temp_2008: Temperature data for 2008
            temp_2024: Temperature data for 2024
            salt_2008: Salinity data for 2008
            salt_2024: Salinity data for 2024

        Returns:
            Whether inputs are valid
        """
        # Check shape consistency
        shapes = [
            temp_2008.shape,
            temp_2024.shape,
            salt_2008.shape,
            salt_2024.shape
        ]

        if len(set(shapes)) != 1:
            logger.error(f"Shape mismatch: {shapes}")
            return False

        # Check data ranges
        temp_valid = (
            np.all(np.isnan(temp_2008) | ((-5 < temp_2008) & (temp_2008 < 40))) and
            np.all(np.isnan(temp_2024) | ((-5 < temp_2024) & (temp_2024 < 40)))
        )

        salt_valid = (
            np.all(np.isnan(salt_2008) | ((0 < salt_2008) & (salt_2008 < 50))) and
            np.all(np.isnan(salt_2024) | ((0 < salt_2024) & (salt_2024 < 50)))
        )

        if not temp_valid:
            logger.warning("Temperature values out of reasonable range [-5, 40] degrees C")

        if not salt_valid:
            logger.warning("Salinity values out of reasonable range [0, 50] PSU")

        return True
